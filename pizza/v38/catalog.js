// One bundle per language reads both yap grams and text.
export const voiceUrl = (hash) => `https://voices.yap.town/${hash}.safetensors`;
export const voices = new Map([
    ['eng', '1f6eacd74e1e51a3f4b61ad1daf624dd2d75e8b3aefb0bdf62aa5c42705f9250'],
    ['fra', '3baab6e7058c5781e108818d75e9c03835d7bad48a68658f8acf242f419d6672'],
    ['deu', '3cb394755c31e65018ab2c2c26247653b4147c03eb95b5014e733a8c02e70866'],
    ['ita', '546d97c3df0de928734763226c45c2829bfa13c264b846cc0e5109ac82371049'],
    ['spa-es', 'd92c585b73a4861445067007e86cc85ea2cde843c38193cabf20cdab488cb2e4'],
    ['spa', '72066f911f5fa75f14e8f059147208c80697f262cc00096522c9aff38fe6b1ea'],
    ['por', 'c6b34014abc73a592436da126c1d7fde83a3bd26ffaa5c0f026e9f0e44bde109'],
    ['rus', 'aa519b8ce1cf395056f55b2ed5b47a609a13983ae890adb297a392a545ad0de2'],
    ['hin', 'd35a4b5bdd2656462d94d3535a4bcc9a4ed2a21f014f09004c1001b87c3ea2c5'],
    ['zho-hans', 'c5b0948722865a0b06c3ab2f151213840778f9e2f4dca5372003f00bb90bc179'],
    ['jpn', '749f153abefd81ebb39d29724692b607b1726ea3db9d1908c41ed694d9c52085'],
    ['kor', '9c0301decdd3b8d9d6f07102c5c5fbe20ee6ffa980d096b2abb852002a3a1d65'],
    ['tha', 'f28f5e183bcfd6d52792af7b67bcab97aa96c4b1d63123cd446168a20b2d0cdd'],
]);
