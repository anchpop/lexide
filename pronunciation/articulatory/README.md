# Articulatory synthesis

A differentiable vocal-tract synthesizer whose mouth is moved by gradient
descent or by a small network, trained only on audio. Mouth geometry → tube
areas → frequency-domain chain-matrix acoustics (with a nasal side branch) →
harmonic + noise source → waveform. Voicing and noise are not free: they
follow from lung pressure, the glottal opening and the air the tract lets
through. The loss is a multi-resolution STFT distance to the source recording.

Two ways to drive the mouth:

- **Direct fit** (`fit.py`): optimize one clip's per-frame mouth, glottis and
  lung pressure against its audio, starting from a fit to free spectral
  envelopes. This is audio → articulation inversion. Keep it free of
  phoneme-specific priors: it is the path that could show a learner what
  *they* did, so it must not be pulled toward native gestures.
- **Network** (`train.py`, `network.py`): phonemes + timing + language +
  speaker + source F0 → controls. Speaker sets anatomy (pharynx and oral
  scale) and source character only, never articulation.

## Files

- `maeda.py`: Maeda's articulatory model (PB1 tables from VTCalcs,
  Apache-2.0, see `maeda_data/`). Seven factors plus velum, resampled to 40
  sections, two-part speaker anatomy scale.
- `synth.py`: tube acoustics (chain matrices, yielding wall, baffled-piston
  radiation, open-glottis termination; preset formants within 10 Hz of
  VTCalcs), aerodynamic source (`aerodynamics`) with a static per-speaker
  colour, smoothness and effort (rest-posture) priors.
- `mri_tract.py`: tract gaps and section lengths measured straight from MRI
  outlines along gridlines, for the tube solver, with no Maeda fit in between.
- `prior.py`: a movement prior. A small denoiser trained on real articulator
  trajectories; `fit.py` charges a fit for how far it sits from its denoised
  self. Trained weights stay in `out/`.
- `fit.py`: the direct fit, with two mouths. `Mouth` is a low-dimensional
  space of real mouths as `mri_tract.py` measures them, with the prior in
  that space; the space is built in `out/mouth/` and stays there. `Maeda`
  is the older one.
- `objective.py`: audio losses, on STFT bins and on band levels.
  `evaluate.py`: phone edit distance between our small phonetizer's free
  decode of the resynthesis and of the original. This is the metric
  throughout. It is never a training loss.
- `prepare.py`: Chirp3-HD English TTS clips with CTC alignment and Praat F0
  (`ablation` = 10 dev clips, `corpus` = 2017 train + 20 held-out
  unseen-sentence clips).
- `render.py`: midsagittal animation with audio.
- `sanity.py`, `test_articulatory.py`: acoustic sanity and regression tests.

## Running

```sh
export LEXIDE_DATA_VENV=~/.venv-articulatory LD_LIBRARY_PATH=/run/opengl-driver/lib
cd /data/coding/lexide/pronunciation
scripts/py-linux.sh articulatory/prepare.py ablation   # or: corpus
scripts/py-linux.sh articulatory/fit.py                # direct fits → out/fit (Maeda, no prior)
scripts/py-linux.sh articulatory/fit.py articulatory/out/mouth/mouth-16.pt  # … in the MRI mouth space, with its prior
scripts/py-linux.sh articulatory/fit.py articulatory/out/prior/prior.pt    # … Maeda with the movement prior
scripts/py-linux.sh articulatory/train.py              # network → out/network-anatomy
scripts/py-linux.sh articulatory/render.py out/network-anatomy/epoch-19/<stem>-fit.npz
scripts/py-linux.sh articulatory/test_articulatory.py
```

The venv holds CUDA torch, numpy, scipy, soundfile, praat-parselmouth,
onnxruntime and matplotlib (`requirements.txt`). Outputs go to `out/`, which is
excluded via `.git/info/exclude`.

**Coordinate compatibility:** contours now use a rigid upper-incisor/palate
anchor, not the current glottal midpoint. Tube lengths, areas and acoustics are
unchanged apart from floating-point roundoff. Older MRI registrations, fitted
controls and contour-supervised checkpoints were learned in a moving frame;
refit/re-register them before evaluating with the new geometry. A single global
translation cannot repair that frame-dependent change. The original inversion
benchmark remains unmodified; its acoustics diagnosis uses a local legacy-module
snapshot under `out/acoustics-diagnosis/`.

## What we found (Nov 2026)

Phone edits are counted against the phonetizer's reading of the original
audio. Lower is better.

| Setup | Edits |
|---|---|
| Direct fit, heuristic Gaussian-tube geometry, 500 steps | 95/179 |
| + constrictions allowed to close | 84/179 |
| + codebook init, 2000 steps | 74/179 |
| Direct fit, heuristic geometry + effort prior, 1000 steps | 96/179 |
| Direct fit, Maeda geometry, same settings | 132/179 |
| Direct fit, Maeda + silence-weighted effort | 147/179 |
| Network, heuristic geometry, 3 epochs | 279/378 held-out |
| Network, Maeda + gesture loss + two-part anatomy, 19 epochs | 229/378 held-out |

- **Gradients can steer a tube model.** Fits are intelligible to the
  phonetizer, but they sound muffled and robotic.
- **The audio loss cannot tell human movement from impostor movement.**
  Fitted controls slammed rail to rail. The tongue hugged the palate, nasals
  never lowered the velum, /k g/ never raised the dorsum, and the mouth
  thrashed in silence. An effort prior (distance from rest) fixes the
  thrashing for little accuracy. Log-mel loss was worse than linear plus
  log-linear STFT.
- **Maeda's model gives real tongue shapes but fits audio worse** than the
  free-form geometry. It still does not make movements human on its own.
- **Phoneme-class gesture hinges** (bilabial closure, nasal velum, alveolar and
  velar constriction), used in the network only, took the network from 0% to
  95%+ on most gesture checks. Velars still fail: the network keeps a near-lip
  constriction that undercuts the dorsal one. These are hand-written rules,
  not evidence of human motion.
- **Per-speaker anatomy is learnable from audio.** The learned pharynx scale
  separates all 30 voices by published gender (female 0.85–0.95, male
  0.98–1.13). The male:female ratio is about 1.18 for the pharynx and 1.06 for
  the oral cavity, matching real anatomy. Nine female oral scales sit on the
  0.85 lower bound, so the range should widen.
- Watch for sigmoid saturation in network outputs: one control once drifted to
  raw −7.7 and froze. The saturation penalty prevents it.

## Clean audio against EMA (Nov 2026)

Direct fits to clean, non-scanner recordings, scored against EMA coils
(BY2014: one French speaker, CC BY-SA; USC-TIMIT EMA: one English speaker,
CC BY). Coils are registered to the model per speaker on separate utterances.
Scripts and results are in `out/clean-inversion/`.

- **The audio-only fit does not move like the speaker on clean audio either.**
  Its tongue points sit as far from the coils as a rest posture does, and its
  trajectories correlate about 0.2 with them. Letting the model follow the
  coils directly reaches 0.7–0.8, so Maeda can make the movements.
- **The audio loss is flat, not wrong.** A fit held near the coils reaches the
  same audio loss as the free fit, with about three times the correlation.
  Started at the coil-following mouth and left free, the fit walks away within
  200 steps and ends at an equal or worse loss. Different starting postures
  end in different mouths with similar losses.
- **Reshaping the loss does not fix this.** A smoothed-envelope loss, an
  envelope loss with level, tilt and broad colour removed, and a coarse-to-fine
  schedule all leave the coil-following mouth and none ranks it first.
- **The coil-following mouth itself sounds no better than a rest posture**
  through our acoustics. Five fleshpoints mapped onto one speaker's factor model
  do not fix constriction areas, the pharynx or the nasal port well enough, so
  it is a movement reference, not an acoustic one.
- **A phone-conditioned starting mouth helps.** Starting the English fits from
  the network's prediction gives a lower audio loss and twice the correlation of
  a neutral start, though the fit still degrades the prediction.
- The yielding wall and radiation fix took the ten TTS clips from 147/179 to
  125/179 edits with nothing else changed.

## Real mouths through the synthesizer (Nov 2026)

Forward direction only: traced MRI outlines in, audio out, scored on two
held-out speakers of the USC 75-speaker corpus. Scripts, numbers, wavs and
figures are in `out/forward/`. Annot-16 is research-only, so nothing derived
from it is in the source tree.

- **Measure the tract from the outlines, not through a Maeda fit.** Gridline
  gaps with Maeda's own α/β and the old source already beat the Maeda-fit
  pipeline, most of all on vowels. Their vowel formants sit near those of the
  recordings: F2 closely, F1 a little low.
- **The audio loss is the wrong thing to calibrate the tract with.** Learning
  α, β and an outline offset end-to-end lowers the loss and corrects F1, but it
  does so by making the tube narrow and insensitive to the mouth. F2 collapses
  toward a neutral tube and fewer phones survive. Left unbounded, it shrinks the
  areas until wall losses flatten every formant. Keep Maeda's values until there
  is a formant-level target.
- **A source that reads level, voicing and tilt from the audio helps a
  little.** Praat calls a large share of the vowel frames in scanner audio
  unvoiced, and the old source is silent there.
- **The renderer is not the limit.** Free per-frame envelopes through the same
  harmonic-plus-noise renderer and the same F0 are read nearly as well as the
  originals.
- **The outlines are.** A network with no physics, from every traced outline to
  spectral envelopes, is hardly more intelligible than the tube model, even on
  speakers it trained on.
- **The true mouth now beats other real mouths.** It scores better than the
  mouths of nearly all other recordings and than itself shifted in time, with
  the minimum at zero shift. It still loses to a free fit: started at the
  truth, a fit walks away and ends lower, and a fit from a neutral mouth does
  not find it.

## What the tube can do on clean audio (Nov 2026)

One area function per 10 ms frame, fitted to the ten TTS dev clips with
nothing between the parameters and the tube: no knots, no effort prior. Each
fit starts from a fit of the tube's own envelopes to free harmonic and noise
envelopes (the renderer's ceiling), then refines on the waveform. Scripts,
wavs, figures and per-class numbers are in `out/physics-ceiling/`.

| Tract, per frame | Old source | + open glottis, speaker colour |
|---|---|---|
| 40 free areas, length, nasal port | 15/179 | 9/179 |
| Maeda's seven factors + velum | 47/179 | 19/179 |
| Free envelopes through the renderer, no tube | | 5/179 |

On 20 held-out clips from 15 voices the right-hand column reads 9/378,
24/378 and 2/378.

- **The tube is not the limit.** Free areas are read nearly as well as the
  renderer allows, and Maeda's eight controls lose a tenth of the phones, not
  the 70% of earlier fits. `fit.py`, unchanged but for the new source, goes
  from 125/179 to 52/179; per-frame controls from an envelope start do the
  rest.
- **Start from envelopes.** The same free tube from a neutral start ends at
  28/179. Fitting the tube to smooth target envelopes first roughly halves
  the errors, and it is what makes Maeda fits work.
- **Two physics changes paid, on every phone class.** A glottis that opens
  into the trachea (one area per frame) damps the formants, which a hard wall
  leaves too sharp: 0.4 dB of log-mel error on vowels with free areas, 0.7 dB
  with Maeda. A static colour per speaker (eight cosine coefficients each for
  voice, breath and hiss) absorbs the glottal spectrum and the level between
  the three sources: 0.5 dB on every class with free areas, about 1 dB with
  Maeda. Free areas can stand in for much of either; Maeda's cannot, and the
  two together take its vowels from 52 to 65 of 73 kept and its stops from 34
  to 41 of 43.
- **Three did not, and are not in `synth.py`.** Noise loaded by the back
  cavity as well as the front, a maxillary sinus on the nasal branch and
  sound radiated by the walls during closure each changed the log-mel error
  of every class by 0.2 dB or less with the others in place.
- **Phone identity is in the areas.** Giving each phone the tract of another
  while keeping its source leaves under a fifth of the phones readable;
  flattening the source while keeping the tract leaves half to two thirds.
- **Free areas are a filter, not a mouth.** They close near the larynx for
  stops, never open the port for nasals and put constrictions anywhere. Maeda's
  factors put /i/ at the palate with a wide pharynx and /s/ behind the teeth,
  but stops close wherever is convenient and nasals are still made with a
  narrow mouth and a shut port. Intelligibility now costs little anatomy; the
  audio still does not say which closure or whether the velum is down.
- An MRI-derived factor space for the mouth fits about as well as Maeda at the
  same size and nearly as well as free areas at twice it, with the same blind
  spots.

## Sound from air flow (Nov 2026)

The free source gains are gone. A frame now has a mouth, a glottal opening
and a lung pressure that moves only every 200 ms. `synth.aerodynamics` works
out voicing, aspiration, frication and release bursts from the air these let
through: steady orifice flow from the lungs through glottis and pharynx, then
mouth and nose side by side, with the pressure behind a closure building over
tens of ms. Flow through a narrow gap also damps the sound passing it.
`fit.py` is the per-frame fit with envelope start, plus a rest-posture prior.
Same clips and scoring as above. Scripts, wavs, figures, videos and numbers
are in `out/aero/`.

| Tract, per frame | Free source gains | Aerodynamic source |
|---|---|---|
| 40 free areas, length, nasal port | 9/179 | 11/179 |
| Maeda's seven factors + velum | 19/179 | 36/179 |

On the 20 held-out clips: free areas 9/378 → 7/378, Maeda 24/378 → 39/378.
The MRI-derived mouth space pays about what Maeda does.

- **Silence no longer needs a closure.** With the old gains the Maeda fits
  kept the mouth sealed through 93% of non-speech. Now lung pressure falls to
  1 cmH2O there against 4 in speech (the clip's peak is 8 by definition), the
  mouth is sealed in 14% of silent frames and sits near its rest posture.
- **The mouth alone carries half the phones.** With lung pressure and glottis
  held flat over the clip, Maeda fits still get half read, two thirds of the
  fricatives among them. Over half of /p t k/ release with a burst that
  nothing but the stored pressure makes.
- **Free areas pay nothing for it; Maeda and the MRI space pay.** Their
  errors roughly double. A closure is now heard, and theirs are in the wrong
  place: /ɡ/ is read as /b/ or /d/, /n/ as /m/.
- **Each tract has one closure for everything.** Stops are shut about as
  often as before (80%). Maeda now shuts the lips for /t d n/ and /k ɡ ŋ/ as
  well, about 10% of which close at the right place, fewer than when it used
  the tongue blade for all. The MRI space still uses the tongue blade, and so
  gets half of /t d n/ and few of the others.
- **The loss does not care where.** Moving every such closure to its textbook
  place with open lips and refining both mouths ends 0.4% higher in loss, less
  than two runs of the same fit differ, and most of the moved closures stay.
  Soft floors, so that shut lips still feel a gradient, changed nothing.
- **The nasal port stays where it starts.** Started shut, it stays shut: a
  murmur through a 0.05 cm² leak at the lips is a real sound and enough air
  for the folds. With the loss that flow causes in such a gap an open port is
  ten times louder than that leak and twice as loud as a 0.1 cm² one, yet the
  fit takes the leak. Started from the phone network's mouth (ten held-out
  clips), the port stays open on 79% of nasals with the same loss and edits.
  Started half open everywhere, it stays open on most vowels too.
- **Real mouths are no closer.** On the clean EMA recordings the same fit now
  reads far better (BY2014 27/121 edits, was 84/121; USC-TIMIT F1 53/136, was
  109/136), but its movements correlate with the coils as before (0.25 and
  0.22, was 0.21 and 0.21; coil-following ceiling 0.79 and 0.70) and its
  tongue points are further off (6.4 and 7.9 mm, was 4.9 and 5.9, a rest
  posture 4.8 and 5.8). Started at the coil-following mouth it walks away to
  the same loss (0.34 and 0.42). Held at that mouth, the sound is far worse
  (loss 1.6–1.7 against 1.0).
- **Smoother is not more human here.** Ten times the smoothness slows the
  controls from 11 to 4.5 ranges per second, leaves the closures where they
  were and costs phones (52/179 against 33/179 before the flow loss was
  added). The rest-posture prior costs none.
- The network takes the two source numbers but has not been retrained. Old
  checkpoints keep their mouths; their source heads were reset
  (`out/aero/migrate.py`), so their audio means nothing until then.

## A prior for how mouths move (Nov 2026)

`prior.py` learns what real movement looks like and `fit.py` can hold a fit
to it. The data are the USC rtMRI outlines of 14 speakers (two more held
out), followed frame by frame with Maeda's controls in the palate-anchored
frame, so the prior lives in the space the fit, the renderer and the EMA
benchmark already use. A denoiser over 0.6 s of six factors and the velum is
trained on them, each speaker centred on their own mean posture. In a fit,
the penalty is the distance between the controls and their denoised version
at a random noise level, the speaker's mean posture is a free offset, and
the larynx (which the outlines do not show) is held near one height. No
phone or audio enters the prior. Scripts, tables, figures and videos are in
`out/prior/` (`summary.txt`); everything derived from Annot-16 stays there.

- **The old fits did not move like mouths, and the prior can tell.** Their
  controls crossed their whole range many times a second and sat outside
  the span of real mouths in most frames. Real controls do neither. On
  half-second windows the denoiser separates held-out speakers' movement
  from the old fits and from real frames shuffled in time perfectly, and
  from real movement at double speed almost always. A Gaussian on single
  frames cannot do any of this; second-order linear dynamics can.
- **With the prior the fit moves at human speed and stays in range.** At
  weight 0.3 the speed distribution and the share of out-of-range frames
  match those of the held-out speakers. This is what makes the videos look
  like a mouth instead of a flicker.
- **It costs phones.** The ten dev clips go from 36/179 edits to 52/179 at
  weight 0.1, 81/179 at 0.3 and 112/179 at 1, where nothing closes any
  more; the 20 held-out clips from 39/378 to 118/378 at 0.3. The fast
  movement was doing acoustic work: with realistic motion the Maeda tract
  loses stops, vowels and approximants. Asking the prior about nothing finer
  than 0.3 sd buys back few phones and lets the speed double.
- **It brings the fit somewhat closer to real mouths.** Against the EMA
  coils, correlation rises from 0.25 to 0.32 (BY2014) and from 0.22 to 0.44
  (USC-TIMIT F1); the coil-following ceiling is 0.79 and 0.70. Tongue points
  are a little nearer (5.5 and 7.5 mm, was 6.4 and 7.9) but still further
  off than a rest posture. Started at
  the coil-following mouth, the fit still walks away, less far (0.41 and
  0.48, was 0.34 and 0.42). Fits to the held-out MRI speakers' scanner audio
  show the same: nearer the real controls and outlines than without the
  prior, far from following them.
- **It does not choose the closure or open the port.** Lips still close for
  /t d n/ and /k ɡ ŋ/, and the port stays shut on nasals. A prior about
  movement says a lip closure and a tongue closure are equally human; only
  the audio can say which was made, and our loss does not: with the prior
  on, moving the closures to their textbook place and refining still ends
  under 1% higher in loss.
- **MRI at 2.4 mm does not show closures.** Outlines a pixel apart leave
  Maeda's lips ajar, so the lip opening was also fitted to the measured lip
  gap, with anything under 1 mm shut. The tongue cannot be treated this way:
  /i/ sits as close to the palate as /k/ in these outlines. Real mouths, as
  Maeda follows them, therefore close fully in a minority of their own
  stops, and the prior has seen few true closures. The velum-to-wall
  distance is a weak reading of the port, mapped so that it errs toward
  shut.

## A mouth made of real mouths (Nov 2026)

`fit.Mouth` is a second mouth for the direct fit. A mouth is what
`mri_tract.py` measures on an MRI frame: 36 gaps between wall and tongue from
glottis to lips, the section lengths, and how far the velum is off the
pharynx wall. The space is the mean mouth of the same 14 speakers, eight ways
their mean mouths differ (a free, lightly penalised offset per clip, since
every voice we fit is an unseen speaker), 16 principal components of movement
about a speaker's own mean, and the port. The prior is last round's denoiser,
trained in those coordinates. Gap to area is Maeda's α/β and nothing is
calibrated on audio. The loss has a second term on band levels
(`objective.BandLoss`). No phone enters the fit or the prior. Scripts,
tables, wavs and videos are in `out/mouth/` (`summary.txt`); the space and
its prior stay there.

| Direct fit | Dev edits | Held-out |
|---|---|---|
| Maeda, no prior | 36/179 | 39/378 |
| Maeda, prior at human speed | 81/179 | 118/378 |
| Maeda, band-level loss, no prior | 28/179 | |
| Maeda, band-level loss, prior at human speed | 80/179 | |
| Mouth space, band-level loss, no prior | 13/179 | |
| Mouth space, band-level loss, prior at human speed | 24/179 | 22/378 |

- **Human-speed movement no longer costs intelligibility.** At the prior
  weight where the fits move as fast as real mouths (0.5), the mouth space
  reads better than Maeda did with no prior at all. Almost no frame leaves
  the range of real mouths, and the denoiser can hardly tell the fits from
  held-out speakers' movement (AUC 0.66, held-out clips 0.76; 1.0 without
  the prior, when the same space moves six times too fast). Weights 0.3
  and 1 give 19 and 25 edits, a third too fast and a third too slow.
  `Maeda` is no longer the best direct-fit mouth. It stays for the network
  and for `render.py`, which draws only Maeda mouths;
  `out/mouth/animate.py` draws these.
- **It was the mouth, not the loss.** Two renders of one mouth with
  different noise differ a third to a quarter as much in band levels as in
  STFT bins. Adding the term takes Maeda from 36 to 28 edits without the
  prior. With the prior it only looks better: the loss doubled, so the same weight
  holds the mouth half as hard. At the weight that restores human speed
  (0.6) Maeda is back at 80/179. The mouth space fits the band levels as
  well as 40 free areas without the prior (0.28 over the clip, 0.31 within
  60 ms of stops; free areas 0.32 and 0.36) and nearly so with it (0.37 and
  0.43; Maeda with its prior 0.55 and 0.62).
- **The true mouth is still not a good-sounding mouth.** Held-out speakers'
  measured mouths through the tube, with only the source fitted to the
  scanner audio, end at a band-level loss of 1.39 and 213/269 edits; fits
  end near 0.4. The same speaker's mouth from 3 s later is worse on both
  (1.58, 238/269), but a motionless mean mouth scores a lower loss (1.08)
  while being read worst (258/269). The space is worth having for its
  shapes and its movement, not because the outlines sound right.
- **Outlines a pixel apart cannot say what touches.** Calling every gap under
  0.5 or 1 mm shut closes more real stops at the right place and seals as
  many vowels, and the true mouth sounds worse at each step (band-level
  1.30 with none, then 1.71 and 2.13). So the tongue gets no dead zone. The
  lips do, as last round: lips within 1 mm are shut, which makes most real
  lip stops read shut, touches few vowels and costs the true mouth little
  (1.39). Measured this way, real mouths close at the right place in most
  lip and tongue-tip stops and a minority of dorsal ones, far more than
  when Maeda followed them. That is the ceiling for what this prior can
  teach about closures.
- **The closure is still wherever is convenient.** The fit narrows lips and
  tongue tip together for every stop and leaves the dorsum down: on the dev
  clips 15% of /p b m/, 51% of /t d n/ and none of /k ɡ ŋ/ close at the
  right place (held-out 29%, 45%, 15%). Re-making each closure at the three
  places and comparing the candidates on the frames around it
  (`out/place/search.py`, in this space) does not find it either: the
  candidate at the true place has a 3% lower local loss on average, the
  first time the sign is right, but it wins in 17 of 41 closures, and the
  fit as it stands is right in 21, most stops being alveolar. Not adopted.
- **The port stays shut on every nasal.** The velum's outline (its main
  component, its height) reads the port no better than its distance from
  the wall. A discriminant trained on phone labels would read it better and
  is not used. The prior has the port among its coordinates, but a port
  that stays shut for half a second is ordinary real movement, and the
  audio is as happy with a murmur through a leak. Caveat: in these fits a
  hard floor on the coupling gave the audio exactly zero gradient on a shut
  velum, so only the priors could open it. The floor is now smooth; the
  result has not been rerun.
- **Sixteen components.** At the same prior weight eight read 33/179 and
  cannot shut the lips, not even on real mouths; 24 read 22/179 and fit a
  little closer (band-level 0.34 against 0.37). The priors of 8, 12, 16 and 24 components all tell real
  movement from the same movement at double speed. Twelve was not fitted.
- **Swapping mouths still destroys the speech** (162/179 edits when each
  phone gets the mouth of another, 172/179 with one mean mouth), and flat
  lung pressure and glottis leave half the phones (94/179).
- **It moves like a mouth, not like the speaker's mouth.** Fitted to the
  held-out MRI speakers' scanner audio from a neutral start, the coordinates
  correlate 0.10 with the real ones (0.26 over the first four components,
  0.25 per gridline gap), and the gaps follow the measured movement no
  better than a mouth held still. Started at the truth the fit stays nearer
  (0.53) and ends at a higher loss than the neutral start (band-level 0.44
  against 0.39): the audio loss is not lowest at the truth. Maeda with its
  prior gave 0.17 and 0.55 on its own controls.
- The EMA comparison was not rerun: the coils are registered to Maeda's
  fleshpoints, and gaps along gridlines have none.

## Next

1. Make the audio say where the closure is and whether the port is open.
   The mouth now fits near stops as well as free areas do, moves like a
   mouth, and still closes at the lips and tongue tip together with the port
   shut. The tube's own bursts and transitions differ from real ones (see
   `out/place/cues.txt`), so the candidate at the true place wins by 3%, not
   by enough. Fix the burst and frication spectra against real stops first.
2. Teach the prior what the audio's source says about the mouth: sustained
   voicing behind a sealed mouth means an open port. The MRI corpus has the
   audio to learn this from, with no phone labels.
3. Give the prior real contact: from the MRI image intensity or a finer
   corpus. Dorsal closures are the ones the outlines show least.
4. Retrain the network with the aerodynamic source, a colour per speaker and
   this mouth. Its mouth is the only start so far that keeps the port open on
   nasals.
5. In Maeda fits over half of a fricative's noise is aspiration through a
   narrowed tract, not frication at the constriction (free areas: under a
   tenth). Check the two noise levels against flow measurements before
   trusting which one a fit picks.
