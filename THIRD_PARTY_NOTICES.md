# Third-party code

`core/` vendors code from upstream research projects. Their licenses apply to those files, not the license of this repository.

| Folder | Upstream | License |
|---|---|---|
| `core/lita/` | [NVlabs/LITA](https://github.com/NVlabs/LITA) | NVIDIA Source Code License-NC (non-commercial, research or evaluation only). See `core/lita/LICENSE` |
| `core/llava/`, `core/mora/model/llava/` | [haotian-liu/LLaVA](https://github.com/haotian-liu/LLaVA) | Apache 2.0. See the `LICENSE` in each folder |
| `core/mora/model/segment_anything/` | [facebookresearch/segment-anything](https://github.com/facebookresearch/segment-anything) | Apache 2.0. See `LICENSE` |
| `core/mora/` (MoRA, LISA wrappers, dataset utils) | MoRA / GroundMoRe (CVPR 2025) and [dvlab-research/LISA](https://github.com/dvlab-research/LISA) | See the upstream repositories |
| `core/mora/davis2017/` | [davisvideochallenge/davis2017-evaluation](https://github.com/davisvideochallenge/davis2017-evaluation) | See upstream |
| `core/sevila/` | Wrapper around [Yui010206/SeViLA](https://github.com/Yui010206/SeViLA) (LAVIS) | See upstream |

Model weights (SAM ViT-H, MoRA-LISA-7B, LITA-13B, SeViLA) and the GroundMoRe data are not included and keep their own licenses.
