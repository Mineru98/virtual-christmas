# 에셋 규격

## 1. 공통

- 단위: 1 유닛 = 1 m
- 좌표: 이 문서의 배치 좌표는 Blender 기준 (x, y, z)이다. +Y가 북쪽, +Z가 위쪽이다.
- 좌표 변환: three.js 좌표 = (x, z, -y). GLB는 Y-up으로 내보낸다. JSON 파일의 좌표는 three.js 기준으로 기록한다.
- 정면: 건물과 캐릭터의 정면은 Blender 기준 -Y, glTF 기준 +Z
- 원점: 오브젝트의 바닥 중심. 회전하는 부품은 회전축의 위치
- 내보내기 전에 rotation과 scale을 적용한다.
- 이름: 영문 소문자와 하이픈만 사용한다.
- Blender 실행: `/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -P <script>`
- 외부 에셋: CC0만 사용한다. 사용한 항목의 이름, 출처 URL, 라이선스를 `assets-src/credits.md`에 기록한다.
- 유료 생성 서비스는 사용하지 않는다.

## 2. 폴더

| 경로 | 내용 | 담당 |
| --- | --- | --- |
| `assets-src/blender/` | 생성 스크립트(.py), 원본(.blend) | 모델링 |
| `assets-src/export/` | 압축하지 않은 GLB, JSON | 모델링 |
| `assets-src/bakes/` | 라이트맵 EXR | 모델링 |
| `assets-src/previews/` | 확인용 렌더 PNG | 모델링 |
| `assets-src/3d-builds/` | 3D Builds에서 내려받은 STL | 사용자 |
| `public/models/` | 압축한 웹용 파일 | 웹 |
| `src/` | 웹 코드 | 웹 |

## 3. 장면

- 시간: 해가 진 직후의 이른 밤. 눈이 내린다.
- 하늘: 지평선에 주황색과 보라색 노을이 남아 있다.
- 달빛과 하늘빛: 남서쪽 위에서 비추는 약한 청보라색
- 인공조명: 창문, 가로등, 처마 전구, 모닥불은 2000~2500 K. 장면 밝기의 대부분을 차지한다.
- 재질: 실제 재질에 가까운 PBR. 단색 만화풍 재질은 사용하지 않는다.
- 건물: 목조 골조 오두막. 통나무와 목재 판재의 비중을 높이고 따뜻한 갈색을 사용한다. 지붕, 창틀, 난간에 쌓인 눈, 처마 고드름, 문에 걸린 리스, 처마를 따라 걸린 전구
- 하늘, 별, 달, 내리는 눈은 웹에서 만든다.

## 4. 배치

| 이름 | 위치 (x, y) | 크기 | 비고 |
| --- | --- | --- | --- |
| 광장 | (0, 0) | 반지름 16 | 다져진 눈, 일부 드러난 돌바닥 |
| 트리 | (0, 0) | 높이 12, 최대 반지름 4.3 | 5절 |
| `church` | (-8, 27) | 7 x 11, 종탑 높이 14 | 광장 중심을 향한다 |
| `cottage-a` | (6, 26) | 7 x 6, 2층 | 광장 중심을 향한다 |
| `cottage-b` | (17, 21) | 6.5 x 6 | 광장 중심을 향한다 |
| `cottage-c` | (-26, 9) | 6.5 x 6 | 광장 중심을 향한다 |
| `cottage-d` | (-27, -5) | 6 x 5.5 | 광장 중심을 향한다 |
| `shop-bakery` | (25, 10) | 7 x 6 | 진열창, 간판 자리(글자 없음) |
| `shop-toy` | (-19, 20) | 7 x 6 | 진열창, 간판 자리(글자 없음) |
| `stall-a`, `stall-b` | (-9.5, 14), (10, 14) | 3 x 2 | 줄무늬 천막 노점 |
| 빙판 | (21, -11) | 타원 반지름 8.5 x 6.5 | 높이 0, 가장자리에 눈 둔덕 |
| 모닥불 | (-16, -9) | 반지름 0.7 | 통나무 벤치 2개, 중심에서 2.2 |
| 눈 벽 | (-5, -20), (5, -20) | 폭 2.5, 높이 0.9 | 서로 마주 본다 |
| 가로등 8개 | 반지름 14.5, 각도 22.5 + 45k도 | 높이 3.4 | |
| 스위치 2개 | (-5.2, -4.2), (5.2, -4.2) | 높이 1.1 | 손잡이가 달린 상자 |
| 눈사람 자리 | (-9.5, -14.5) | 반지름 2.2 | 비워 둔다 |
| 등불 자리 | (9.5, -18.5) | 반지름 2.2 | 비워 둔다 |
| 숲 | 반지름 34~55 | 90그루 이상 | 인스턴스 |
| 산 | 반지름 180~260 | | 원경 |

- 걸을 수 있는 범위: 반지름 32
- 지형 메시: 반지름 60. 광장은 평평하고 바깥쪽은 완만하게 높아진다.
- 문 높이 2.1, 캐릭터 키 1.4~1.5

## 5. 트리

파일: `assets-src/export/tree.glb`, `assets-src/export/tree-anchors.json`

- 잎은 바닥에서 1.1 위부터 시작한다. 받침은 반지름 1.6, 높이 0.5의 돌 화단이다.
- 윤곽: 가지가 층을 이루는 불규칙한 전나무. 원뿔 형태로 만들지 않는다.
- 가지 텍스처: 바늘잎까지 모델링한 가지를 렌더링하여 알파 카드용 텍스처로 굽는다. 1024 x 1024, 색상과 알파, 노멀
- 잎 메시: 하나로 합친다. 머티리얼 1개, `alphaMode: MASK`

| 노드 | 삼각형 상한 |
| --- | --- |
| `tree-foliage` | 45,000 |
| `tree-foliage-lod1` | 14,000 |
| `tree-trunk` | 1,500 |
| `tree-planter` | 1,500 |

- `tree-foliage`, `tree-foliage-lod1`의 `COLOR_0`: R = 가려짐(안쪽 0, 바깥쪽 1), G = 쌓인 눈의 양, B = 바람에 흔들리는 정도, A = 무작위 위상

`tree-anchors.json`:

```json
{
  "topper": { "p": [0, 12, 0] },
  "ornaments": [{ "p": [0, 0, 0], "n": [0, 0, 0] }],
  "lights": [[0, 0, 0]]
}
```

- `ornaments`: 140개 이상. 바깥쪽 가지 끝, 간격 0.45 이상, 높이 1.4~10.5
- `lights`: 700개 이상. 나선형 전구 줄을 따라 아래에서 위로 정렬

## 6. 마을

파일: `assets-src/export/village.glb`, `assets-src/export/forest.glb`, `assets-src/export/forest.json`, `assets-src/export/colliders.json`

| 항목 | 삼각형 상한 |
| --- | --- |
| `village.glb` 전체 | 75,000 |
| 지형 | 14,000 |
| 오두막, 상점 각각 | 6,000 |
| 교회 | 7,000 |
| 노점 각각 | 2,500 |
| `forest-tree-a`, `forest-tree-b` 각각 | 450 |
| `backdrop-mountains` | 1,000 |

- 머티리얼: 10개 이하. 반복 PBR 텍스처 1024 x 1024 이하
- 고정된 메시는 머티리얼별로 합친다. 이름은 `static-terrain-<material>`, `static-buildings-<material>`
- `TEXCOORD_0`: 반복 텍스처. `TEXCOORD_1`: 라이트맵. 겹치지 않고 0~1 범위, 2048 기준 여백 4픽셀 이상

분리된 노드:

| 노드 | 내용 |
| --- | --- |
| `bell` | 원점은 위쪽 회전축, 로컬 X축으로 흔들린다 |
| `bell-rope` | 바닥에서 손이 닿는 높이까지 내려온다 |
| `switch-left`, `switch-right` | 손잡이만 포함. 원점은 회전축, 로컬 X축 -35도~+35도 |
| `rink-ice` | 빙판 표면, 머티리얼 이름 `ice` |
| `emissive-windows`, `emissive-lamps`, `emissive-eaves` | 발광 표면 |
| `backdrop-mountains` | 산 |

빈 노드:

- `fx-fire`, `fx-chimney-01`부터, `fx-lamp-01`~`fx-lamp-08`
- `spot-spawn-a` (-0.8, -13), `spot-spawn-b` (0.8, -13), `spot-gift` (0, -5.6), `spot-photo` (0, -9.5)
- `spot-bell`: 종탑 정면의 바닥
- `spot-switch-left`, `spot-switch-right`: 각 스위치 정면의 바닥
- `spot-seat-01`~`spot-seat-04`: 통나무 벤치의 앉는 위치
- `spot-snowman` (-9.5, -14.5), `spot-lantern` (9.5, -18.5)

`forest.json`:

```json
[{ "variant": "a", "p": [0, 0, 0], "ry": 0, "s": 1 }]
```

`colliders.json`:

```json
[
  { "type": "circle", "x": 0, "z": 0, "r": 1.7 },
  { "type": "box", "x": 0, "z": 0, "hx": 1, "hz": 1, "ry": 0 }
]
```

## 7. 라이트맵

| 파일 | 크기 | 포함하는 빛 |
| --- | --- | --- |
| `terrain-sky.exr`, `buildings-sky.exr` | 2048 | 달빛과 하늘빛 |
| `terrain-lamp.exr`, `buildings-lamp.exr` | 2048 | 창문, 가로등, 처마 전구 |
| `terrain-tree.exr`, `buildings-tree.exr` | 2048 | 트리 전구 |
| `terrain-fire.exr`, `buildings-fire.exr` | 2048 | 모닥불 |

- 모든 파일은 흰색 조명으로 굽고 밝기만 저장한다. 색은 웹에서 입힌다.
- `assets-src/bakes/lightmaps.json`에 파일별 최댓값과 99.5 백분위 값을 기록한다.
- Cycles Diffuse, 직접광과 간접광, 색상 제외
- 트리를 배치한 상태에서 굽는다.
- 256 샘플 이상, 노이즈 제거, 16비트 half float, 선형 색 공간

## 8. 캐릭터

파일: `assets-src/export/character-a.glb`, `assets-src/export/character-b.glb`

| 항목 | `character-a` (남자) | `character-b` (여자) |
| --- | --- | --- |
| 키 | 1.50 | 1.42 |
| 머리 | 짧은 흑갈색 #33251F | 가슴까지 내려오는 갈색 생머리 #4B3026 |
| 모자 | 회색 니트 비니 #6F7C8D, 흰색 방울 | 흰색 니트 비니 #EEF2F6, 빨간색 방울 |
| 상의 | 남색 무늬 스웨터 #27466B, 가슴에 흰색과 빨간색 마름모 띠 | 빨간색 더플코트 #B4303B, 나무 단추 3개, 흰색 털 밑단과 소매 |
| 목도리, 장갑 | 빨간색 니트 #B4303B | 남색 니트 #27466B |
| 하의 | 차콜색 바지 #2A3342 | 짙은 자주색 타이츠 #3B3140 |
| 신발 | 갈색 방한 부츠 #6A452E | 흰색 털이 달린 갈색 부츠 #8A5A3C |

- 인형풍 비율의 남녀. 머리 높이는 키의 약 3분의 1
- 얼굴: 작은 타원형 눈, 옅은 볼 홍조, 짧은 미소. 두 캐릭터의 얼굴 크기와 배치는 같다.
- 니트는 짜임, 털은 결, 코트는 펠트 질감이 노멀 맵에서 구분되어야 한다.
- 캐릭터당 삼각형 10,000 이하, 머티리얼 1개, 1024 x 1024 텍스처(색상, 노멀, ORM)
- 두 캐릭터가 같은 뼈대를 사용한다. 뼈 40개 이하, 정점당 영향 4개 이하
- 모프 타깃: `blink`, `smile`
- 애니메이션: 30 fps, 제자리 동작

| 클립 | 길이(초) | 반복 |
| --- | --- | --- |
| `idle` | 4.0 | O |
| `walk` (1.5 m/s) | 1.0 | O |
| `run` (3.6 m/s) | 0.7 | O |
| `skate` | 1.6 | O |
| `sit` | 3.0 | O |
| `heart-left`, `heart-right` | 2.0 | O |
| `wave` | 1.6 | X |
| `throw` (놓는 시점 0.42) | 0.9 | X |
| `reach` | 1.2 | X |
| `pull` | 1.2 | X |
| `push` | 1.0 | X |
| `cheer` | 1.6 | X |
| `roll` (큰 눈덩이 굴리기, 1.0 m/s) | 1.2 | O |
| `release` (두 손으로 등불 띄우기) | 1.8 | X |
| `roast` (앉아서 막대를 앞으로 내밀기) | 3.0 | O |
| `hold-left`, `hold-right` | 1프레임 | 팔 자세 |

- 오른손과 왼손의 뼈 이름은 `hand-r`, `hand-l`이다.
- `hold-left`: 왼손이 몸 중심에서 옆으로 0.36, 높이 0.55에 온다. `hold-right`는 좌우 대칭이다.
- `heart-left`는 정면에서 볼 때 왼쪽에 선 캐릭터, `heart-right`는 오른쪽에 선 캐릭터가 사용한다. 두 캐릭터의 간격은 0.7이고, 안쪽 팔을 머리 위로 올려 손끝이 맞닿는다.

## 9. 소품

### 9.1 3D Builds 소품

위치: `assets-src/3d-builds/`

| 파일 | 웹에서의 크기 | 삼각형 상한(감축 후) |
| --- | --- | --- |
| `star-topper.stl` | 높이 0.9 | 1,500 |
| `bauble.stl` | 높이 0.22 | 500 |
| `snowflake.stl` | 높이 0.28 | 500 |
| `bell-ornament.stl` | 높이 0.22 | 500 |
| `gift-box.stl` | 폭 0.6, 뚜껑과 몸통 분리 | 2,000 |

### 9.2 활동 소품

파일: `assets-src/export/activity-props.glb`

| 노드 | 내용 | 크기 | 삼각형 상한 |
| --- | --- | --- | --- |
| `snowball-large` | 굴리는 눈덩이. 표면이 고르지 않은 구, 원점은 중심 | 지름 1 | 900 |
| `snowman-hat` | 검은색 펠트 모자 | 지름 0.5 | 500 |
| `snowman-scarf` | 빨간색 니트 목도리 | 안쪽 지름 0.42 | 700 |
| `snowman-nose` | 당근. 원점은 굵은 쪽 끝 | 길이 0.22 | 120 |
| `snowman-coal` | 눈과 단추로 쓰는 석탄 | 지름 0.06 | 60 |
| `snowman-arm` | 나뭇가지. 원점은 몸통에 꽂는 끝 | 길이 0.7 | 250 |
| `wish-lantern` | 종이 등불. 머티리얼 이름 `lantern-paper` | 높이 0.75 | 500 |
| `marshmallow-stick` | 나뭇가지. 원점은 손잡이 끝 | 길이 0.9 | 120 |
| `marshmallow` | 모서리가 둥근 원기둥. 머티리얼 이름 `marshmallow` | 지름 0.07 | 200 |

- 머티리얼 4개 이하, 512 x 512 텍스처

## 10. 완료 조건 (트리, 마을)

1. 5~7절의 파일이 모두 지정한 경로에 있다.
2. `npx @gltf-transform/cli validate` 결과에 오류가 없다.
3. 빈 Blender 장면에 GLB를 다시 불러와 노드 이름, 경계 상자, `TEXCOORD_1`, `COLOR_0`, 삼각형 수를 측정하고 `assets-src/export/stats.json`에 기록한다.
4. 상한을 넘은 항목이 없다.
5. `assets-src/previews/`에 다음 렌더가 있다: `tree-full.png`, `tree-closeup.png`, `village-from-spawn.png`, `village-from-spawn-portrait.png`(390 x 844 비율), `village-from-rink.png`, `village-from-bonfire.png`, `lightmap-check.png`
6. 스크립트를 처음부터 다시 실행하면 같은 결과가 나온다.

## 11. 완료 조건 (캐릭터, 활동 소품)

1. 8절과 9.2절의 파일이 모두 지정한 경로에 있다.
2. `npx @gltf-transform/cli validate` 결과에 오류가 없다.
3. 빈 Blender 장면에 GLB를 다시 불러와 키, 삼각형 수, 뼈 수, 정점당 영향 수, 클립 이름과 길이, 모프 타깃을 측정하고 `assets-src/export/stats-characters.json`에 기록한다.
4. 상한을 넘은 항목이 없다.
5. `assets-src/previews/`에 다음 렌더가 있다: `characters-front.png`, `characters-back.png`, `characters-face.png`, `characters-fabric.png`, `characters-clips.png`(클립별 대표 자세), `activity-props.png`
6. 모든 클립에서 발이 바닥을 뚫지 않고, 옷과 몸이 서로 뚫고 나오지 않는다.
7. 스크립트를 처음부터 다시 실행하면 같은 결과가 나온다.
