// Glottal cycle scheduler (pizza.source). Each cycle draws its period
// independently: 1 + depth * u nominal cycles, u uniform in [-1, 1) from a hash
// of the cycle number and seed, depth read at the cycle's first sample. The
// remaining phase carries across calls in nominal cycles, so chunked streaming
// reproduces one whole-utterance call.
#include <stdint.h>

void cycles(int n, const float *hz, const float *depth, float rate, uint32_t seed,
            double *state, float *phase, float *speed) {
    double pos = state[0], period = state[1];
    uint32_t cycle = (uint32_t)state[2];
    for (int i = 0; i < n; i++) {
        if (pos >= period) {
            pos -= period;
            uint32_t x = (++cycle) + seed;
            x = (x ^ (x >> 16)) * 0x7feb352du;
            x = (x ^ (x >> 15)) * 0x846ca68bu;
            x ^= x >> 16;
            period = 1. + depth[i] * (2. * (x / 4294967296.) - 1.);
        }
        double p = pos / period;
        phase[i] = (float)(p - (p >= .5));
        speed[i] = (float)(1. / period);
        pos += hz[i] / rate;
    }
    state[0] = pos;
    state[1] = period;
    state[2] = cycle;
}
