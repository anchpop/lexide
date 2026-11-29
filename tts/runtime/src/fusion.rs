//! Fuse common exporter decompositions after constant folding. Only private intermediates
//! can disappear. A graph output counts as an additional reader.
use crate::proto::{Attr, Node};
use crate::tensor::{Data, Tensor};
use std::collections::HashMap;

fn readers(nodes: &[Node], outputs: &[String]) -> HashMap<String, usize> {
    let mut counts = HashMap::new();
    for name in nodes.iter().flat_map(|n| &n.inputs).chain(outputs) {
        *counts.entry(name.clone()).or_default() += 1;
    }
    counts
}

pub fn fuse(
    nodes: Vec<Node>,
    outputs: &[String],
    constants: &HashMap<String, Tensor>,
) -> Vec<Node> {
    if !nodes.iter().any(|n| {
        n.op == "Conv"
            && n.inputs
                .get(1)
                .and_then(|w| constants.get(w))
                .is_some_and(|w| w.shape.len() == 4)
    }) {
        return nodes;
    }
    let uses = readers(&nodes, outputs);
    let mut spatial = HashMap::<String, usize>::new();
    let mut queue = nodes.into_iter();
    let mut result = Vec::new();
    while let Some(first) = queue.as_slice().first() {
        let patterns: &[&str] = match first.op.as_str() {
            "Reshape" => &[
                "Reshape",
                "InstanceNormalization",
                "Shape",
                "Reshape",
                "Mul",
                "Add",
            ],
            "Div" => &["Div", "Erf", "Add", "Mul", "Mul"],
            "ReduceMean" => &[
                "ReduceMean",
                "Sub",
                "Pow",
                "ReduceMean",
                "Add",
                "Sqrt",
                "Div",
                "Mul",
                "Add",
            ],
            "Pad" => &["Pad", "Conv"],
            _ => &[],
        };
        let count = patterns.len();
        let node = if count > 0
            && let Some(ns) = queue.as_slice().get(..count)
            && ns.iter().zip(patterns).all(|(n, op)| n.op == *op)
            && let Some(node) = replacement(ns, constants, &spatial, &uses)
        {
            queue.nth(count - 1);
            node
        } else {
            queue.next().unwrap()
        };
        let channels = match node.op.as_str() {
            "Conv" | "ReflectDepthwise7" | "ZeroDepthwise7" => node
                .inputs
                .get(1)
                .and_then(|w| constants.get(w))
                .filter(|w| w.shape.len() == 4)
                .map(|w| w.shape[0]),
            "SpatialLayerNorm" => spatial.get(&node.inputs[0]).copied(),
            "Mul" | "Add" if node.inputs.len() == 2 => {
                let channel = |name: &str| {
                    spatial.get(name).copied().or_else(|| {
                        match constants.get(name)?.shape.as_slice() {
                            [1, c, 1, 1] => Some(*c),
                            _ => None,
                        }
                    })
                };
                let a = channel(&node.inputs[0]);
                a.filter(|_| a == channel(&node.inputs[1]))
            }
            _ => None,
        };
        if let Some(c) = channels {
            spatial.insert(node.outputs[0].clone(), c);
        }
        result.push(node);
    }
    blocks(result, outputs, constants)
}

fn replacement(
    n: &[Node],
    c: &HashMap<String, Tensor>,
    spatial: &HashMap<String, usize>,
    uses: &HashMap<String, usize>,
) -> Option<Node> {
    for intermediate in &n[..n.len() - 1] {
        let [output] = intermediate.outputs.as_slice() else {
            return None;
        };
        if uses.get(output).copied().unwrap_or(0)
            != n.iter()
                .flat_map(|s| &s.inputs)
                .filter(|v| *v == output)
                .count()
        {
            return None;
        }
    }
    let input = |i: usize, j: usize| n[i].inputs.get(j).map(String::as_str);
    let output = |i: usize| n[i].outputs.first().map(String::as_str);
    let scalar = |i, j| {
        let t = c.get(input(i, j)?)?;
        match &t.data {
            Data::F32(v) if t.shape.is_empty() => Some(v[0]),
            _ => None,
        }
    };
    let x = input(0, 0)?;
    let mut attrs = vec![];
    let (op, inputs) = match n[0].op.as_str() {
        "Pad" => {
            let w = c.get(input(1, 1)?)?;
            if n[0].inputs.len() != 2
                || input(1, 0) != output(0)
                || w.shape.len() != 4
                || w.shape[1..] != [1, 7, 7]
                || n[1].int("group", 1) != w.shape[0] as i64
                || !matches!(n[1].ints("pads"), None | Some([0, 0, 0, 0]))
                || c.get(input(0, 1)?)?.i64() != [0, 0, 3, 3, 0, 0, 3, 3]
            {
                return None;
            }
            let op = match n[0].str("mode", "constant") {
                "reflect" => "ReflectDepthwise7",
                "constant" => "ZeroDepthwise7",
                _ => return None,
            };
            for attr in ["strides", "dilations"] {
                if !matches!(n[1].ints(attr), None | Some([1, 1])) {
                    return None;
                }
            }
            if n[1].str("auto_pad", "NOTSET") != "NOTSET" {
                return None;
            }
            attrs.push(("group".into(), Attr::Int(w.shape[0] as i64)));
            let mut inputs = n[1].inputs.clone();
            inputs[0] = x.into();
            (op, inputs)
        }
        "Div" => {
            if !spatial.contains_key(x)
                || scalar(0, 1)? != std::f32::consts::SQRT_2
                || input(1, 0) != output(0)
                || input(2, 0) != output(1)
                || scalar(2, 1)? != 1.0
                || input(3, 0) != Some(x)
                || input(3, 1) != output(2)
                || input(4, 0) != output(3)
                || scalar(4, 1)? != 0.5
            {
                return None;
            }
            ("Gelu", vec![x.into()])
        }
        // GroupNorm(1, C) in the v16 TorchScript export. InstanceNormalization
        // sees one channel per batch; the learned channel affine follows the reshape.
        "Reshape" => {
            let channels = *spatial.get(x)?;
            let g = input(4, 1)?;
            let b = input(5, 1)?;
            if c.get(input(0, 1)?)?.i64() != [0, 1, -1]
                || n[0].int("allowzero", 0) != 0
                || input(1, 0) != output(0)
                || c.get(input(1, 1)?)?.f32() != [1.]
                || c.get(input(1, 2)?)?.f32() != [0.]
                || input(2, 0) != Some(x)
                || n[2].int("start", 0) != 0
                || n[2].int("end", 4) < 4
                || input(3, 0) != output(1)
                || input(3, 1) != output(2)
                || input(4, 0) != output(3)
                || input(5, 0) != output(4)
                || c.get(g)?.shape != [channels, 1, 1]
                || c.get(b)?.shape != c.get(g)?.shape
            {
                return None;
            }
            attrs.push(("epsilon".into(), Attr::Float(n[1].float("epsilon", 1e-5))));
            ("SpatialLayerNorm", vec![x.into(), g.into(), b.into()])
        }
        "ReduceMean" => {
            let channels = *spatial.get(x)?;
            for i in [0, 3] {
                if n[i].int("keepdims", 1) != 1 || c.get(input(i, 1)?)?.i64() != [1, 2, 3] {
                    return None;
                }
            }
            if input(1, 0) != Some(x)
                || input(1, 1) != output(0)
                || input(2, 0) != output(1)
                || scalar(2, 1)? != 2.0
                || input(3, 0) != output(2)
                || input(4, 0) != output(3)
                || input(5, 0) != output(4)
                || input(6, 0) != output(1)
                || input(6, 1) != output(5)
                || input(7, 0) != output(6)
                || input(8, 0) != output(7)
            {
                return None;
            }
            let (g, b) = (input(7, 1)?, input(8, 1)?);
            if c.get(g)?.shape != [1, channels, 1, 1] || c.get(g)?.shape != c.get(b)?.shape {
                return None;
            }
            attrs.push(("epsilon".into(), Attr::Float(scalar(4, 1)?)));
            ("SpatialLayerNorm", vec![x.into(), g.into(), b.into()])
        }
        _ => return None,
    };
    Some(Node {
        op: op.into(),
        inputs,
        outputs: n.last()?.outputs.clone(),
        attrs,
    })
}

/// The depthwise op remains separate. Fuse the norm through the residual add.
fn blocks(nodes: Vec<Node>, outputs: &[String], constants: &HashMap<String, Tensor>) -> Vec<Node> {
    let uses = readers(&nodes, outputs);
    let fused_block = |n: &[Node]| -> Option<Node> {
        let [dw, norm, expand, act, contract, mul, add, ..] = n else {
            return None;
        };
        let pw = |n: &Node, co, ci| {
            n.op == "Conv"
                && n.inputs.len() == 3
                && constants
                    .get(&n.inputs[1])
                    .is_some_and(|w| w.shape == [co, ci, 1, 1])
                && constants.get(&n.inputs[2]).is_some_and(|b| b.shape == [co])
                && n.int("group", 1) == 1
                && n.str("auto_pad", "NOTSET") == "NOTSET"
                && matches!(n.ints("strides"), None | Some([1, 1]))
                && matches!(n.ints("dilations"), None | Some([1, 1]))
                && matches!(n.ints("pads"), None | Some([0, 0, 0, 0]))
        };
        if !(matches!(dw.op.as_str(), "ReflectDepthwise7" | "ZeroDepthwise7")
            && norm.op == "SpatialLayerNorm"
            && pw(expand, 64, 32)
            && pw(contract, 32, 64)
            && (act.op == "Relu" || (act.op == "Gelu" && act.str("approximate", "none") == "none"))
            && mul.op == "Mul"
            && add.op == "Add"
            && constants.get(&dw.inputs[1])?.shape[0] == 32
            && n[..5].windows(2).all(|p| p[1].inputs[0] == p[0].outputs[0])
            && n[1..6].iter().all(|n| uses.get(&n.outputs[0]) == Some(&1))
            && add.inputs.first() == dw.inputs.first()
            && add.inputs.get(1) == mul.outputs.first())
        {
            return None;
        }
        let [left, right] = mul.inputs.as_slice() else {
            return None;
        };
        let scale = if left == &contract.outputs[0] {
            right
        } else if right == &contract.outputs[0] {
            left
        } else {
            return None;
        };
        if constants.get(scale)?.shape != [1, 32, 1, 1] {
            return None;
        }
        let inputs = [
            &dw.outputs[0],
            &dw.inputs[0],
            &norm.inputs[1],
            &norm.inputs[2],
            &expand.inputs[1],
            &expand.inputs[2],
            &contract.inputs[1],
            &contract.inputs[2],
            scale,
        ]
        .into_iter()
        .cloned()
        .collect();
        Some(Node {
            op: "WavePointwise".into(),
            inputs,
            outputs: add.outputs.clone(),
            attrs: vec![
                ("epsilon".into(), Attr::Float(norm.float("epsilon", 1e-6))),
                ("relu".into(), Attr::Int((act.op == "Relu") as _)),
            ],
        })
    };
    let mut nodes = nodes.into_iter();
    let mut result = Vec::new();
    while nodes.len() > 0 {
        let fused = fused_block(nodes.as_slice());
        result.push(nodes.next().unwrap());
        if let Some(fused) = fused {
            nodes.nth(5);
            result.push(fused);
        }
    }
    result
}
