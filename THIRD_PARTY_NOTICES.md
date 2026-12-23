# Third-party notices

InstantTrack started from [supermimic_vibed](https://github.com/zita-ch/supermimic_vibed) (mjlab port),
an unofficial reimplementation of SuperMimic by Chong Zhang. Portions of `src/instanttrack/` and
`tools/` are derived from it and are used under its MIT License, reproduced below as that license
requires.

```
MIT License

Copyright (c) 2026 ETH Zurich, Chong Zhang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## BlinkMimic

Since v1.3, InstantTrack includes code from [BlinkMimic](https://github.com/fuyichen0725/blinkmimic) by Fuyi Chen,
itself a derivative of InstantTrack. Portions of `src/instanttrack/`, `tools/` and `scripts/` are derived from it and are
used under its MIT License, reproduced below as that license requires.

```
MIT License

Copyright (c) 2026 Fuyi Chen
Copyright (c) 2026 Huy-Quang-Dao (InstantTrack, from which this software is derived)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Unitree G1

The G1 geometry and URDF are from Unitree Robotics. The MuJoCo XML is the model generated from that robot description for the G1 training campaign. The BSD-3-Clause notice accompanies the assets. [Unitree source](https://github.com/unitreerobotics/unitree_ros/tree/ed3803887b2690d445b534084df0c50d7507d76a/robots/g1_description) · [Asset license](data/g1_description/LICENSE)

## NVIDIA SOMA Retargeter

The pinned submodule carries its own license and asset notices. [Upstream notices](https://github.com/NVIDIA/soma-retargeter/tree/cbdb2b494a2af82137bf9b6f15122d60167281c4/licenses)

## Motion data and resulting policy

Training data includes [Motion Data by Bones Studio](https://bones.studio/). Use of the underlying dataset is subject to the BONES Motion Capture Dataset License Agreement. The acquisition tools fetch data from the original publishers. [BONES-SEED terms](https://huggingface.co/datasets/bones-studio/seed/blob/2f59b2077b9da34dd4e43618e705c7cb962c9a66/LICENSE.md) · [NVIDIA SMPL release](https://huggingface.co/nvidia/GEAR-SONIC/tree/6733128a3d8a523b1418b06bca3cdf61c8b0987f/bones_seed_smpl)
