# Literature Context for RTL-ML V3

## Scope boundary

RTL-ML V2 and standard automatic modulation recognition (AMR) overlap in their
use of I/Q samples and learned classifiers, but they do not currently answer the
same question. RadioML assigns modulation labels such as BPSK, QAM16, or WBFM
under controlled synthetic/channel conditions. RTL-ML V2 assigns local
service/context labels such as NOAA weather, APRS, pager, or 433 MHz sensors at
preselected center frequencies. V3 uses RadioML as an independent probe of what
the 17 features capture, not as evidence that the original 96.9% result was an
AMR result.

## Primary references

1. T. J. O’Shea, J. Corgan, and T. C. Clancy, “Convolutional Radio Modulation
   Recognition Networks,” 2016, arXiv:1602.04105.
   https://arxiv.org/abs/1602.04105
2. T. J. O’Shea, N. West, M. Vondal, and T. C. Clancy, “Semi-Supervised Radio
   Signal Identification,” 2016, arXiv:1611.00303.
   https://arxiv.org/abs/1611.00303
3. T. J. O’Shea, T. Roy, and T. C. Clancy, “Over-the-Air Deep Learning Based
   Radio Signal Classification,” 2017, arXiv:1712.04578.
   https://arxiv.org/abs/1712.04578
4. E. E. Azzouz and A. K. Nandi, *Automatic Modulation Recognition of
   Communication Signals*, Springer/Kluwer, 1996.
   https://doi.org/10.1007/978-1-4757-2469-1
5. L. Breiman, “Random Forests,” *Machine Learning*, vol. 45, pp. 5–32, 2001.
   https://doi.org/10.1023/A:1010933404324
6. DeepSig, “Datasets,” historical RadioML2018.01A and RadioML2016.10A
   documentation and license notice.
   https://www.deepsig.ai/datasets/

## Method implications

- O’Shea’s modulation-recognition work evaluates raw or learned features across
  explicit modulation labels, SNRs, and channel impairments. It therefore
  provides a relevant independent benchmark but not a like-for-like label set.
- The over-the-air study explicitly treats carrier offset, symbol rate, and
  multipath as experimental variables. V3 must likewise treat receiver/channel
  and capture context as possible confounders rather than assume invariance.
- Breiman’s Random Forest combines many randomized decision trees. Each tree
  votes; averaging the votes usually improves stability over one tree and can
  model nonlinear feature interactions with low CPU and memory cost. That makes
  it attractive for ARM deployment, but it does not make the predicted vote
  fractions automatically calibrated probabilities.
- The current DeepSig page labels the open RadioML datasets historical, notes
  known errata, recommends real over-the-air data for new work, and licenses the
  files CC BY-NC-SA 4.0. The benchmark must state those caveats and cannot be
  redistributed under RTL-ML’s MIT license.
