# rs06_quadruped URDF (v15) — 2026-12-15 (최신)

로봇 합본 **`ROBOT_r11_v8_R8D_PRINTTOL_CRANKSHEET_HUBFILL_PINGLUE_CAGECLEAN_ROLLSPACER_2026-12-15.f3d`** 를 월드 좌표 그대로 내보내 만든 URDF. 방식은 v14 와 같다.

| 항목 | v14 (10-27) | **v15 (12-15)** |
|---|---|---|
| 다리 | 하이브리드 다리 R6 | **11-25 최신 다리** — 판금 크랭크 · 커버 (AL5052), 허브 메움, 종아리 위 브래킷 R8D, 케이지 정리 (CLEAN), 롤 스페이서 링 4T (PA612-CF) |
| 몸통 | A안 통 + 앞 · 뒤판 | R3 셸 (XT30 홈) + 앞 · 뒤판 R2 + PC 뚜껑 |
| 전장 | 3.2 kg 배치 추정 | **v14 와 같음** (3.2 kg, 위치 · 크기 v13 배치, 실측 아님) |
| CAD 질량 | 13.49 kg | **13.98 kg** |
| 총질량 | 16.87 kg | **17.36 kg** (CAD 13.98 + 전장 3.20 + 몸통 체결구 추정 0.18) · 5 kg 상자판 19.16 kg |
| base / hip / thigh / calf | 3.578 / 0.804 / 1.384 / 0.291 kg | **3.928 / 0.804 / 1.391 / 0.319 kg** |
| 관절 위치 | 롤 x ±180.5 · y ±68, 피치 · 무릎 x ±257 | 같음 (CAD 에서 RS02 · RS06 · 로드 베어링 위치 다시 확인) |
| 종아리 길이 · 발 반지름 · 서기 base 높이 | 239.7 / 24.77 mm · 0.3948 m | 같음 |

- 무릎 4절 링크 점 (로드 베어링 위 · 아래) 은 CAD 에서 다시 재서 v14 값과 같음을 확인. 비 1.34 – 1.74 (55 – 135°), 서기 1.53.
- 합본에서 숨겨진 몸통 모터 와셔 (HW_M3X14_DIN433, 48개 33.6 g) 는 넣지 않음 (몸통 체결구 추정 0.18 kg 에 포함으로 봄).
- 검증: 오류 0 · 경고 0 (기본 · 5 kg 판), 자기 충돌 0 (0 자세 · 서기), 서기 무게중심 지지 다각형 안. MuJoCo 서기 2 s 유지 (base 0.3862 m, 발 접촉 4).
- **간섭 검사는 하지 않음.**
- 재생성: Fusion 에서 `export_bodies_rs06_v15.py` (run → finish) → `build_urdf_rs06_v15.py` → `build_mjcf_rs06_v15.py` → `validate_urdf_v15.py`.

## 파일
| 파일 | 내용 |
|---|---|
| `rs06_quadruped.urdf` | 기본 (전장 3.2 kg 배치) |
| `rs06_quadruped_payload5kg.urdf` | 전장을 5 kg 상자 하나로 (비교용) |
| `meshes/` | 링크별 · 재질별 STL (m) |
| `mjcf/` | MuJoCo 모델 3개 |
| `urdf_summary.json` · `validation_report.json` · `knee_linkage.csv` | 수치 |
