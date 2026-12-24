# 외부 에셋 출처

트리와 마을의 머티리얼에 사용한 외부 에셋입니다. 모두 CC0 1.0이며, 각 에셋 페이지에서 2026-12-24에 확인했습니다.

| 머티리얼 | 에셋 | 제작 | 출처 | 라이선스 | 해상도와 형식 | 실제로 쓰는 맵 |
| --- | --- | --- | --- | --- | --- | --- |
| `snow` | Snow010A | ambientCG | https://ambientcg.com/a/Snow010A | CC0 1.0 | 2K, JPG | Displacement |
| `snow` | Snow005 | ambientCG | https://ambientcg.com/a/Snow005 | CC0 1.0 | 2K, JPG | NormalGL |
| `cobble` | cobblestone_floor_08 | Poly Haven, Rob Tuytel | https://polyhaven.com/a/cobblestone_floor_08 | CC0 1.0 | 2K, JPG (disp는 PNG) | diff, disp, nor_gl, ao, rough |
| `stone` | japanese_stone_wall | Poly Haven, Rico Cilliers, Charlotte Baglioni, Dario Barresi | https://polyhaven.com/a/japanese_stone_wall | CC0 1.0 | 2K, JPG (disp는 PNG) | diff, disp, nor_gl, ao, rough |
| `wood` | Planks023A | ambientCG | https://ambientcg.com/a/Planks023A | CC0 1.0 | 2K, JPG | Color, NormalGL, AmbientOcclusion, Roughness, Displacement |
| `plaster` | Plaster001 | ambientCG | https://ambientcg.com/a/Plaster001 | CC0 1.0 | 2K, JPG | Color, NormalGL, Roughness, Displacement |
| `shingle` | roof_slates_02 | Poly Haven, Rob Tuytel | https://polyhaven.com/a/roof_slates_02 | CC0 1.0 | 2K, JPG (disp는 PNG) | diff, nor_gl, ao, rough |
| `metal` | Metal038 | ambientCG | https://ambientcg.com/a/Metal038 | CC0 1.0 | 2K, JPG | Color, NormalGL, Roughness |
| `fabric` | Fabric036 | ambientCG | https://ambientcg.com/a/Fabric036 | CC0 1.0 | 2K, JPG | Color, NormalGL, AmbientOcclusion, Roughness |
| `ice` | Ice003 | ambientCG | https://ambientcg.com/a/Ice003 | CC0 1.0 | 2K, JPG | Color |

2K는 2048 x 2048 픽셀입니다.

## 원본을 다시 받는 방법

`assets-src/blender/textures/`는 저장소에 올리지 않습니다. 머티리얼을 다시 만들려면 원본을 아래 위치에 받아야 합니다.

- 위치: `assets-src/blender/textures/source/<에셋 이름>/`
- ambientCG: 에셋 페이지에서 `2K-JPG`를 받아 압축을 풉니다. 파일 이름은 `Snow010A_2K-JPG_Displacement.jpg`와 같은 형식입니다.
- Poly Haven: 에셋 페이지에서 해상도를 2K로 고르고 맵을 하나씩 받습니다. disp만 PNG이고 나머지는 JPG입니다. 파일 이름은 `cobblestone_floor_08_diff_2k.jpg`와 같은 형식입니다.
- 받은 뒤 `assets-src/blender/build-materials.sh`를 실행하면 웹용 텍스처가 만들어집니다.

## 외부 에셋을 쓰지 않은 항목

- `glow`: `materials.py`가 실내를 모델링하고 렌더해서 만듭니다.
- 트리의 가지, 나무껍질, 돌 화단 텍스처와 숲의 텍스처: `build-textures.py`와 `build-forest.py`가 만듭니다.
- 트리, 건물, 지형, 시설물, 산의 모델: 저장소의 스크립트로 만듭니다.
- 캐릭터와 활동 소품의 모델, 동작, 텍스처: `character-*.py`와 `props-*.py`가 만듭니다.
