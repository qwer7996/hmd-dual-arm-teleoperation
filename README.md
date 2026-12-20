# HMD 기반 6-DOF 듀얼암 로봇 원격 제어 시스템

HMD로 사용자의 팔 관절 자세를 받아, 14개 Dynamixel 모터로 구성된 양팔 로봇(팔당 6자유도 + 그리퍼)을 실시간으로 따라 움직이게 하는 원격 제어 시스템입니다.

- 📄 **논문**: 김민철, **오지훈**, 박찬호, 황수호, 이동섭, 김진훈, 옥승호, "HMD기반 6자유도 듀얼암 로봇 원격 제어 시스템", *2026 한국정보기술학회 하계종합학술대회* — **우수논문상(동상)**
- 🏷 ICT 한이음 드림업 프로젝트 · 부산 RISE 사업(2026-RISE-02-009-000) 지원
- 🏫 동의대학교 인공지능로봇연구소(RECS)

| 가상 인물 동작 재현 | 로봇 팔 동작 재현 | 관절 좌표 추적 |
|---|---|---|
| ![](docs/images/a_virtual_human.png) | ![](docs/images/b_robot_arm.png) | ![](docs/images/c_joint_tracking.png) |

---

## 시스템 구조

```
 HMD + 바디트래킹 ──▶ UE5 가상 인물 (팔 본 쿼터니언)
                          │  UDP :5000 (JSON)
                          ▼
            ┌──────── teleop/vr_dual_arm_control.py ────────┐
            │ 1. Unwrap (±180° 불연속 제거)                  │
            │ 2. T-Pose 캘리브레이션 → 관절각 변환            │
            │ 3. EMA 필터 (α = 0.4)                          │
            │ 4. 좌/우 가상 방어벽(Virtual Wall) 충돌 차단    │
            │ 5. 동적 Time-based Profile (30~80 ms)          │
            └───────────────┬────────────────────────────────┘
                            │ GroupSyncWrite (1 Mbps, 14축 동시)
                            ▼
              Dynamixel 양팔: 왼팔 ID 11~17 / 오른팔 ID 21~27
```

## 핵심 구현

| 문제 | 해결 | 코드 |
|---|---|---|
| 쿼터니언→오일러 변환 시 ±180° 경계에서 관절각이 튀는 현상 | 이전 프레임 기준 Unwrap 처리 | `teleop/vr_dual_arm_control.py` |
| 양팔이 서로 또는 몸체와 부딪힐 위험 | 관절각 조합으로 좌/우 가상 방어벽을 따로 판정하고, 위험한 쪽 팔만 차단 | `check_virtual_wall_left/right()` |
| 14축을 하나씩 쓰면 생기는 통신 지연 | `GroupSyncWrite`로 한 패킷에 동시 전송 | `DualArmDxl.write_arms()` |
| 큰 각도 변화에서 생기는 급격한 움직임 | 변화량에 따라 Profile 시간을 30~80 ms 사이로 동적 조정 | `DYN_PROFILE_*` |
| 센서 떨림이 모터 떨림으로 전달됨 | 관절별 EMA 필터 | `teleop/vr_dual_arm_control_filtered.py` |
| UE5 60 Hz 수신 시 CPU 과부하 | 파싱은 30 Hz, 3D 시각화는 15 Hz로 분리 | `RECV_PARSE_HZ`, `VIZ_UPDATE_HZ` |
| UE5 리그를 바꿀 때마다 축 매핑을 손으로 다시 맞춰야 함 | 동작별 변수 변화폭을 측정해 매핑을 자동 산출 (모터 쓰기 없이 실행) | `teleop/axis_auto_calibrate.py` |

## 폴더 구성

```
teleop/      VR → 양팔 실시간 제어, 축 매핑 자동 보정
playback/    VR 녹화 CSV 모션을 양팔로 재생 (재생/일시정지/프레임 이동)
motion/      CSV 없이 키프레임으로 동작을 고르는 키보드 제어기
simulator/   Three.js 양팔 3D 시뮬레이터 (브라우저에서 바로 실행)
tactile/     PaXini PX-6AX GEN3 촉각센서 데이터 파이프라인 (더미 소스 + 시리얼 소스)
cad/         촉각센서 고정부, 센서-그리퍼 결합 모델 (STL)
```

## 실행

```bash
pip install -r requirements.txt

# 하드웨어 없이 확인
python3 playback/dual_arm_csv_motion_play.py --simulate
python3 motion/motion_selector.py --simulate

# 실기체
python3 teleop/vr_dual_arm_control.py --device /dev/ttyUSB0      # UDP 5000 수신
python3 teleop/vr_dual_arm_control.py --no-robot                 # 로봇 없이 시각화만
python3 motion/motion_selector.py --port /dev/ttyUSB0

# 촉각 파이프라인 (센서 없이 더미 데이터로 시각화·녹화)
cd tactile && python3 paxini_dummy_visualizer.py
```

시뮬레이터는 `simulator/dual_arm_3d_simulator.html`을 브라우저로 열면 됩니다.

## 하드웨어 이슈 기록: 축 매핑

실기체를 조립한 뒤, 명령한 관절과 다른 관절이 움직이거나 방향이 반대로 도는 문제가 있었습니다.
관절을 하나씩 구동해 시뮬레이터와 비교한 결과 모터 ID 12↔13, 14↔15가 바뀌어 있었고, 오른팔 J1은 회전 방향이 반대였습니다.
이 경험을 바탕으로, 매핑을 실측 데이터로 다시 계산하는 `axis_auto_calibrate.py`를 만들었습니다.

## 촉각센서 (진행 중)

촉각센서 실물이 도착하기 전에, 실제 센서와 같은 형태의 데이터(6축 힘/토크 + 탁셀 배열)를 만드는 더미 소스로 시각화·녹화(CSV/HDF5) 파이프라인을 먼저 만들었습니다.
센서를 연결할 때는 `tactile_io.SerialTactileSource`로 데이터 소스만 바꾸면 나머지 코드를 그대로 씁니다.

## 한계 · 다음 단계

- 정량 평가(조작 지연, 관절 추종 오차)는 아직 하지 않았습니다. 다음 단계로 타임스탬프 로그를 기반으로 측정할 계획입니다.
- 촉각 피드백을 원격조작 루프에 넣는 작업은 진행 중입니다.
- 원격조작으로 모은 시연 데이터를 모방학습에 쓰는 방향으로 확장하고 있습니다.
