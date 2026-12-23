# Third-party tools, weights and data

RoomTwin calls the components below. **None of them is included in this repository.** `setup.sh` downloads them from their own sites, and you must accept their
terms. This list says what we found in the licence files; it is not legal advice. "Not checked" means that no licence file was opened.

**Some components do not allow commercial use:** the weights of Depth Pro 2 and CuTR, and two NVIDIA libraries that TRELLIS.2 needs.
MaskClustering has no licence at all. The Apache-2.0 licence of RoomTwin does not change this.

## Needed for every room

| component | version | used in | licence |
|---|---|---|---|
| [LiteReality-Agent](https://github.com/LiteReality/LiteReality-Agent) | `28ffe1f` | base of `src/litereality_agent/` (this code **is** included, see [NOTICE](NOTICE)) | Apache-2.0 |
| [Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2) code | `aa389cbb` | focal, depth | Apple software licence (`LICENSE`) |
| Depth Pro 2 weights | `depthpro2-h`, `depthpro2-fov` | focal, depth | Apple Machine Learning Research Model licence (`LICENSE_MODEL`): "exclusively for Research Purposes", which it defines as non-commercial |
| [ml-cubifyanything](https://github.com/apple/ml-cubifyanything) (CuTR) code | `0808123` | stage1 | Apple software licence. Short pieces are adapted in `stage1/rgbd_scene/t3chain/cutr_1014b/common.py` (up directions, box corner formula) and `model.py` (model loading, sample layout, pre-processing) |
| CuTR weights | `cutr_rgbd.pth` | stage1 | Apple Machine Learning Research Model licence: research only, non-commercial. The CA-1M data (not used here) is CC BY-NC-ND 4.0 |
| [Grounded-Segment-Anything](https://github.com/IDEA-Research/Grounded-Segment-Anything) | `126abe63` | gsam, small props | Apache-2.0 |
| [GroundingDINO](https://github.com/IDEA-Research/GroundingDINO) (inside it) and `groundingdino_swint_ogc.pth` | | gsam | Apache-2.0 (code); terms of the checkpoint not checked separately |
| [Segment Anything](https://github.com/facebookresearch/segment-anything) (inside it) and `sam_vit_h_4b8939.pth` | | gsam, small props | Apache-2.0 (its README says the model too) |
| [bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased) | | text encoder of GroundingDINO | Apache-2.0 (tag on its model page) |
| [MaskClustering](https://github.com/PKU-EPIC/MaskClustering) | `eb2d41c` | gsam | **no licence file in the repository**. Without a licence, all rights stay with its authors: ask them before you use it beyond private testing or pass it on. Its default mask network CropFormer (CC BY-NC 4.0) is not used here |
| [COLMAP](https://github.com/colmap/colmap) | 3.9.1 | features, map | BSD |
| [FFmpeg](https://ffmpeg.org/legal.html) | 6.1 | decode, videos | LGPL or GPL, depending on the build |
| [Blender](https://www.blender.org/about/license/) | 5.1.2 | harness, visuals | GPL |
| [MuJoCo](https://github.com/google-deepmind/mujoco) | 4.0.1 | harness, visuals | Apache-2.0 |
| [PyTorch3D](https://github.com/facebookresearch/pytorch3d) | 0.7.8 | gsam | BSD |
| [CoACD](https://github.com/SarahWeiii/CoACD), [tetgen (Python)](https://github.com/pyvista/tetgen) | 1.0.14, 0.8.4 | colliders, soft bodies | MIT; but the TetGen library inside the `tetgen` package is **AGPL** |
| PyTorch, NumPy, SciPy, OpenCV, Open3D, Pillow, Matplotlib, trimesh, scikit-image, scikit-learn, networkx, transformers, timm, ... | see [docs/INSTALL.md](docs/INSTALL.md) | all | permissive licences (not checked one by one) |
| [Codex CLI](https://github.com/openai/codex) and the hosted models | 0.177.4 | stage1, harness, final judge | Apache-2.0 for the program; OpenAI terms for the service. **Photos of your room are sent to the service** |

## Only for generated meshes and small props

| component | version | licence |
|---|---|---|
| [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) code and [TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B) weights | `75fbf018` | MIT |
| [nvdiffrast](https://github.com/NVlabs/nvdiffrast), [nvdiffrec](https://github.com/NVlabs/nvdiffrec) (dependencies of TRELLIS.2) | v0.4.0; branch `renderutils` of a fork | NVIDIA source code licences: use for research or evaluation only, not commercial |
| one decoder file of [TRELLIS-image-large](https://huggingface.co/microsoft/TRELLIS-image-large) | | MIT (tag on its model page) |
| [DINOv3](https://ai.meta.com/resources/models-and-libraries/dinov3-license/) ViT-L/16 weights | `dinov3-vitl16-pretrain-lvd1689m` | DINOv3 License. Access on Hugging Face is gated. Whoever passes the weights on must pass on the licence text; publications must say that DINO Materials were used |
| [grounding-dino-tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny) | `a2bb814d` | Apache-2.0 (tag on its model page) |
| RMBG-2.0 (named in the TRELLIS.2 configuration) | | not used: the code replaces it with a black-background mask |
| OpenAI image API (`gpt-image-2`) | | OpenAI terms. Photo crops of objects are sent to the service |

## Data

| data | use | licence |
|---|---|---|
| [Poly Haven](https://polyhaven.com/license) textures | walls, floors, ceilings; `setup.sh` downloads them | CC0 |
| `tools/vocab_props_indoor.json` (included) | word list for the detector | class names written down from the public category lists of LVIS v1.0 and Objects365 |

## Not included on purpose

No scans, photos, rendered rooms, weights, or example results are in this repository.
