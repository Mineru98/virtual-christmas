# 둘만의 크리스마스 마을

두 사람이 각자의 휴대폰으로 들어와 함께 걷는 3D 크리스마스 마을입니다.

## 실행

```sh
npm install
npm run dev
```

| 명령 | 내용 |
| --- | --- |
| `npm run dev` | 개발 서버 |
| `npm test` | 단위 테스트 |
| `npm run build` | 타입 검사와 배포용 빌드 |
| `npm run assets` | 원본 모델을 압축해서 `public/models`에 저장 |

주소 뒤에 `?q=0`, `?q=1`, `?q=2`를 붙이면 화질 단계를 직접 지정합니다.

## 놀거리

| 장소 | 내용 |
| --- | --- |
| 트리 | 장식 달기, 양쪽 스위치를 함께 눌러 점등하기 |
| 선물 상자 | 편지 주고받기 |
| 교회 | 종 울리기 |
| 모닥불 | 나란히 앉아 마시멜로 굽기 |
| 빙판 | 스케이트 타기 |
| 광장 남서쪽 | 눈덩이를 굴려 눈사람 만들기 |
| 광장 남동쪽 | 소원 등불 띄우기 |
| 어디서나 | 손잡고 걷기, 눈싸움, 사진 찍기 |

## 구조

| 경로 | 내용 |
| --- | --- |
| `src/core` | 렌더러, 화질 조절, 에셋 불러오기, 소리 |
| `src/world` | 하늘, 눈, 트리, 마을, 조명 |
| `src/player` | 캐릭터, 이동, 카메라, 입력 |
| `src/game` | 놀거리 |
| `src/net` | 초대 링크, 두 사람의 연결, 상태 동기화 |
| `src/ui` | 화면 요소 |
| `assets-src` | 모델링 규격과 Blender 스크립트 |

## 에셋

`npm run assets -- <항목>`으로 필요한 것만 변환할 수 있습니다.

| 항목 | 원본 |
| --- | --- |
| `tree` | `assets-src/export/tree.glb`, `tree-anchors.json` |
| `village` | `assets-src/export/village.glb`, `forest.glb`, `forest.json`, `colliders.json`, `assets-src/bakes/*.exr` |
| `people` | `assets-src/export/character-a.glb`, `character-b.glb` |
| `props` | `assets-src/export/activity-props.glb` |
| `ornaments` | `assets-src/3d-builds/*.stl` |

`assets-src/3d-builds`에 `star-topper.stl`, `bauble.stl`, `snowflake.stl`, `bell-ornament.stl`, `gift-box.stl`을 넣고 `ornaments`를 실행하면 기본 모양 대신 사용합니다. 있는 파일만 바뀝니다.

외부 에셋의 이름, 출처, 라이선스는 `assets-src/credits.md`에 기록합니다.

## 연결과 개인정보

- 초대 링크의 `#` 뒤에 방 번호와 암호가 들어 있습니다. 이 부분은 웹 서버로 전송되지 않습니다.
- 이름과 편지는 두 사람의 브라우저에만 저장됩니다. 소원은 저장하지 않습니다.
- 두 휴대폰은 WebRTC로 직접 연결됩니다. 통신망이 직접 연결을 막으면 공개 MQTT 서버를 거치며, 내용은 초대 링크의 암호로 암호화됩니다.
