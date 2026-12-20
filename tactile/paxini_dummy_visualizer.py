"""
PaXini PX-6AX GEN3 촉각 센서 - 더미 데이터 생성기 + 실시간 시각화
================================================================

실제 센서(PX6AX-GEN3-CP-M3025-Core)가 도착하기 전에, 센서가 나중에 보내줄
데이터와 동일한 "형태"를 흉내내어 시각화/로깅 파이프라인을 미리 개발·검증하기
위한 스크립트입니다.

출력 데이터 형태 (실제 센서와 동일하게 맞춤):
    - 6축 힘/토크: Fx, Fy, Fz (N), Tx, Ty, Tz (Nm)
        측정 범위 참고: 법선 Fz 0-25N, 전단 Fx/Fy ±10N (PaXini 공식 스펙)
    - 탁셀 배열: 접촉면의 공간적 압력 분포 (여기서는 16x16 격자로 가정.
      실제 채널 수는 번들 동봉 캘리브레이션 파일(XLSX)로 확인 필요)

시나리오: "물체를 쥐었다가 놓는" 파지 사이클을 상태 머신으로 흉내냅니다.
    IDLE -> CONTACT -> RISE -> HOLD -> SLIP -> RELEASE -> (반복)

나중에 실제 센서가 연결되면, TactileDataSource를 구현하는 클래스
(tactile_io.py의 SerialTactileSource)로 아래 시각화 코드의 `source`만
교체하면 됩니다. 나머지 코드는 그대로 재사용 가능합니다.

녹화: 그래프 창에서 'r' 키를 누르면 녹화 시작/정지되고, 정지 시 자동으로
recordings/ 폴더에 CSV + HDF5로 저장됩니다.

실행:
    pip install numpy matplotlib openpyxl h5py pyserial --break-system-packages   # 필요시
    python3 paxini_dummy_visualizer.py

같은 폴더에 필요한 파일: tactile_types.py, tactile_calibration.py, tactile_io.py
"""

import os
import time
from collections import deque

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.font_manager as fm

from tactile_types import TactileFrame, TactileDataSource
from tactile_io import EpisodeRecorder


TAXEL_ROWS = 16
TAXEL_COLS = 16


def _setup_korean_font():
    """리눅스 환경에서 matplotlib 기본 폰트(DejaVu Sans)는 한글을 지원하지 않아
    그래프의 한글 라벨이 네모(□)로 깨져 보입니다. 설치된 한글 폰트를 찾아 자동 적용하고,
    없으면 설치 안내 메시지를 띄웁니다."""
    candidates = ["NanumGothic", "Noto Sans CJK KR", "Noto Sans KR", "Malgun Gothic", "AppleGothic"]
    available = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.family"] = name
            break
    else:
        print("[경고] 한글 폰트를 찾지 못했습니다. 그래프의 한글이 깨져 보일 수 있습니다.")
        print("       Ubuntu에서 해결: sudo apt install fonts-nanum && fc-cache -f")
    plt.rcParams["axes.unicode_minus"] = False  # 한글 폰트 사용 시 마이너스 기호 깨짐 방지


# ----------------------------------------------------------------------------
# 1. 데이터 구조 / 2. 데이터 소스 인터페이스
#    -> tactile_types.py 로 이동 (TactileFrame, TactileDataSource)
#    순환 import 방지를 위해 여러 모듈에서 공유하는 타입은 별도 파일로 분리했습니다.
# ----------------------------------------------------------------------------


# ----------------------------------------------------------------------------
# 3. 더미 데이터 생성기 - "파지 사이클"을 흉내내는 상태 머신
# ----------------------------------------------------------------------------

class GraspPhase:
    IDLE = "idle"
    CONTACT = "contact"
    RISE = "rise"
    HOLD = "hold"
    SLIP = "slip"
    RELEASE = "release"


class DummyTactileSource(TactileDataSource):
    """
    실제 촉각 센서 없이 그럴듯한 파지 시나리오를 생성.

    - Fz(수직력): 접촉 시 상승 -> HOLD 구간에서 목표값 유지 -> RELEASE 시 하강
    - Fx, Fy(전단력): SLIP 구간에서 스파이크 발생 (미끄러짐 시뮬레이션)
    - Tz(비틀림): SLIP 시 약간의 회전 성분 추가
    - taxel_normal: 접촉 중심에 가우시안 압력 분포, SLIP 시 중심이 이동
    - taxel_shear: 접촉 위치 주변에서 전역 Fx/Fy 방향을 따르는 벡터장
      (PaXini 스펙의 "3차원 배열 분포력" — 탁셀별 법선+전단 측정 — 을 흉내)

    start_delay_sec: 같은 그리퍼가 아닌 다른 팔/센서와 파지 타이밍을 일부러
    어긋나게 하고 싶을 때 사용 (예: 왼팔과 오른팔이 다른 시점에 파지하도록).
    같은 그리퍼의 양쪽 핑거는 start_delay_sec를 동일하게 주면 파지 타이밍이
    자연히 일치합니다 (위상 전환 자체는 rng와 무관하게 경과 시간에만 의존하기 때문).
    """

    PHASE_DURATIONS = {
        GraspPhase.IDLE: 1.0,
        GraspPhase.CONTACT: 0.3,
        GraspPhase.RISE: 0.5,
        GraspPhase.HOLD: 2.0,
        GraspPhase.SLIP: 0.4,
        GraspPhase.RELEASE: 0.6,
    }
    PHASE_ORDER = [
        GraspPhase.IDLE, GraspPhase.CONTACT, GraspPhase.RISE,
        GraspPhase.HOLD, GraspPhase.SLIP, GraspPhase.RELEASE,
    ]

    def __init__(self, sample_rate_hz: float = 100.0, seed=None, start_delay_sec: float = 0.0):
        self.dt = 1.0 / sample_rate_hz
        self.rng = np.random.default_rng(seed)

        self.phase_idx = 0
        self.phase_start_t = -start_delay_sec  # 음수로 시작하면 첫 read()에서 자연스럽게 위상이 앞으로 감김
        self.target_fz = 15.0
        self.contact_center = np.array([TAXEL_ROWS / 2, TAXEL_COLS / 2])
        self.slip_direction = np.zeros(2)
        self._elapsed = 0.0

    def _current_phase(self):
        return self.PHASE_ORDER[self.phase_idx]

    def _advance_phase(self):
        """t_in_phase가 현재 단계 길이를 넘긴 만큼 여러 단계를 한 번에 안전하게 전진.
        (start_delay_sec로 큰 오프셋을 줬을 때도 한 번의 호출로 정확히 따라잡기 위함)"""
        while True:
            phase = self._current_phase()
            duration = self.PHASE_DURATIONS[phase]
            t_in_phase = self._elapsed - self.phase_start_t
            if t_in_phase < duration:
                return t_in_phase
            self.phase_start_t += duration
            self.phase_idx = (self.phase_idx + 1) % len(self.PHASE_ORDER)
            if self._current_phase() == GraspPhase.CONTACT:
                # 새 사이클 시작 -> 목표 파지력 / 접촉 위치 / 슬립 방향을 무작위 재설정
                self.target_fz = self.rng.uniform(8.0, 22.0)
                self.contact_center = np.array([
                    self.rng.uniform(4, TAXEL_ROWS - 4),
                    self.rng.uniform(4, TAXEL_COLS - 4),
                ])
                direction = self.rng.normal(size=2)
                self.slip_direction = direction / (np.linalg.norm(direction) + 1e-6)

    def read(self) -> TactileFrame:
        self._elapsed += self.dt
        t_in_phase = self._advance_phase()

        phase = self._current_phase()
        duration = self.PHASE_DURATIONS[phase]
        progress = min(t_in_phase / duration, 1.0)

        fx = fy = fz = tx = ty = tz = 0.0
        blob_center = self.contact_center.copy()
        blob_sigma = 1.8

        if phase == GraspPhase.IDLE:
            fz = 0.0
        elif phase == GraspPhase.CONTACT:
            fz = self.target_fz * 0.15 * progress
        elif phase == GraspPhase.RISE:
            fz = self.target_fz * (0.15 + 0.85 * progress)
        elif phase == GraspPhase.HOLD:
            fz = self.target_fz
        elif phase == GraspPhase.SLIP:
            fz = self.target_fz * (1.0 - 0.3 * progress)
            slip_mag = 6.0 * np.sin(progress * np.pi)
            fx = self.slip_direction[0] * slip_mag
            fy = self.slip_direction[1] * slip_mag
            tz = 0.4 * np.sin(progress * np.pi * 2)
            blob_center = self.contact_center + self.slip_direction * progress * 2.5
        elif phase == GraspPhase.RELEASE:
            fz = self.target_fz * (1.0 - progress)

        blob_amplitude = max(fz, 0.0) / 25.0

        # 접촉 위치가 손가락 중심에서 벗어나 있는 상태로 Fz가 걸리면
        # X/Y축 모멘트가 발생 (토크 = 위치 오프셋 x 힘, r x F 근사)
        grid_center = np.array([TAXEL_ROWS / 2.0, TAXEL_COLS / 2.0])
        offset = blob_center - grid_center
        moment_scale = 0.01
        tx += offset[0] * max(fz, 0.0) * moment_scale
        ty += -offset[1] * max(fz, 0.0) * moment_scale

        noise = self.rng.normal(scale=0.15, size=6)
        wrench = np.array([fx, fy, fz, tx, ty, tz]) + noise

        taxel_normal = self._render_taxel_normal(blob_center, blob_amplitude, blob_sigma)
        taxel_shear = self._render_taxel_shear(taxel_normal, fx, fy)

        return TactileFrame(timestamp=self._elapsed, wrench=wrench,
                             taxel_normal=taxel_normal, taxel_shear=taxel_shear)

    def _render_taxel_normal(self, center, amplitude, sigma):
        """탁셀별 법선력 분포 (접촉 중심에 가우시안 형태로 압력이 퍼짐)."""
        yy, xx = np.mgrid[0:TAXEL_ROWS, 0:TAXEL_COLS]
        dist_sq = (yy - center[0]) ** 2 + (xx - center[1]) ** 2
        blob = amplitude * np.exp(-dist_sq / (2 * sigma ** 2))
        blob += self.rng.normal(scale=0.01, size=blob.shape)
        return np.clip(blob, 0.0, 1.0)

    def _render_taxel_shear(self, taxel_normal, fx, fy):
        """탁셀별 전단력 벡터장. 접촉(=법선력)이 있는 곳에서만 전역 Fx/Fy 방향으로
        벡터가 나타나도록, 법선력 분포를 가중치로 사용 (PaXini "3차원 배열 분포력" 흉내)."""
        shear = np.zeros((TAXEL_ROWS, TAXEL_COLS, 2))
        shear[..., 0] = taxel_normal * (fx / 10.0)   # 전단력 스펙 범위 ±10N 기준 정규화
        shear[..., 1] = taxel_normal * (fy / 10.0)
        shear += self.rng.normal(scale=0.01, size=shear.shape)
        return shear


# ----------------------------------------------------------------------------
# 4. 실시간 시각화
# ----------------------------------------------------------------------------

class TactileVisualizer:
    AXIS_NAMES = ["Fx", "Fy", "Fz", "Tx", "Ty", "Tz"]
    AXIS_COLORS = ["#D85A30", "#0F6E56", "#185FA5", "#F0997B", "#5DCAA5", "#85B7EB"]

    def __init__(self, source: TactileDataSource, history_sec: float = 5.0,
                 sample_rate_hz: float = 100.0):
        _setup_korean_font()

        self.source = source
        self.sample_rate_hz = sample_rate_hz

        n_history = int(history_sec * sample_rate_hz)
        self.t_hist = deque(maxlen=n_history)
        self.wrench_hist = [deque(maxlen=n_history) for _ in range(6)]

        self.fig = plt.figure(figsize=(13, 7))
        gs = self.fig.add_gridspec(3, 3, width_ratios=[1, 1, 1.3], hspace=0.4, wspace=0.35)
        self.fig.suptitle("PaXini PX-6AX GEN3 더미 데이터 시각화 (센서 미연결 - 시뮬레이션)")

        color_of = dict(zip(self.AXIS_NAMES, self.AXIS_COLORS))
        force_ylim = (-8, 25)
        moment_ylim = (-1.0, 1.0)
        # (축 이름, 단위, 행, 열, y범위) — 힘(Fx,Fy,Fz)은 0열, 모멘트(Tx,Ty,Tz)는 1열에 분리
        layout = [
            ("Fx", "N", 0, 0, force_ylim), ("Tx", "Nm", 0, 1, moment_ylim),
            ("Fy", "N", 1, 0, force_ylim), ("Ty", "Nm", 1, 1, moment_ylim),
            ("Fz", "N", 2, 0, force_ylim), ("Tz", "Nm", 2, 1, moment_ylim),
        ]

        self.line_by_axis = {}
        col_master_ax = {0: None, 1: None}  # 열별 x축 스크롤 기준 축 (맨 아래 축)
        for name, unit, row, col, ylim in layout:
            ax = self.fig.add_subplot(gs[row, col], sharex=col_master_ax[col])
            col_master_ax[col] = ax  # 같은 열이면 계속 갱신되어 마지막(맨 아래) 축이 남음
            (line,) = ax.plot([], [], color=color_of[name], linewidth=1.3)
            ax.set_ylim(*ylim)
            ax.set_ylabel(f"{name} ({unit})", fontsize=9)
            ax.grid(alpha=0.25)
            ax.tick_params(labelsize=8)
            if row < 2:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel("시간 (s)", fontsize=9)
            self.line_by_axis[name] = line

        self.ax_bottom_force = col_master_ax[0]   # Fz 축 (힘 열의 x축 기준)
        self.ax_bottom_moment = col_master_ax[1]  # Tz 축 (모멘트 열의 x축 기준)

        self.ax_heat = self.fig.add_subplot(gs[:, 2])
        self.heat_im = self.ax_heat.imshow(
            np.zeros((TAXEL_ROWS, TAXEL_COLS)), vmin=0, vmax=1, cmap="inferno"
        )
        self.ax_heat.set_title("탁셀 압력 분포")
        self.ax_heat.set_xticks([])
        self.ax_heat.set_yticks([])
        self.fig.colorbar(self.heat_im, ax=self.ax_heat, fraction=0.046, label="정규화 압력")

        self.fig.subplots_adjust(top=0.90)
        self.anim = None
        self.samples_per_frame = 1

        # -- 녹화 기능 -----------------------------------------------------
        self.recorder = EpisodeRecorder()
        self.rec_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recordings")
        self.rec_text = self.fig.text(
            0.5, 0.945, "", ha="center", va="center", fontsize=10, color="#D85A30"
        )
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self._refresh_rec_text()

    def _refresh_rec_text(self):
        if self.recorder.recording:
            self.rec_text.set_text(f"● 녹화 중  ({len(self.recorder)} 프레임)  —  'r' 키로 정지")
        else:
            self.rec_text.set_text("녹화 대기 중  —  'r' 키를 눌러 시작")

    def _on_key(self, event):
        if event.key != "r":
            return
        if not self.recorder.recording:
            self.recorder.start()
            print("[녹화 시작]")
        else:
            self.recorder.stop()
            os.makedirs(self.rec_dir, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            csv_path = os.path.join(self.rec_dir, f"episode_{stamp}.csv")
            h5_path = os.path.join(self.rec_dir, f"episode_{stamp}.h5")
            self.recorder.export_csv(csv_path)
            try:
                self.recorder.export_hdf5(h5_path, TAXEL_ROWS, TAXEL_COLS)
                print(f"[녹화 저장 완료] {csv_path}\n                  {h5_path}"
                      f"  ({len(self.recorder)} 프레임)")
            except RuntimeError as e:
                print(f"[녹화 저장] CSV는 저장됨: {csv_path}  (HDF5 저장 실패: {e})")
        self._refresh_rec_text()

    def _update(self, _frame):
        frame = None
        for _ in range(self.samples_per_frame):
            frame = self.source.read()
            self.t_hist.append(frame.timestamp)
            for i in range(6):
                self.wrench_hist[i].append(frame.wrench[i])
            self.recorder.add_frame(frame)

        t_arr = np.array(self.t_hist)
        for i, name in enumerate(self.AXIS_NAMES):
            self.line_by_axis[name].set_data(t_arr, np.array(self.wrench_hist[i]))

        if len(t_arr) > 1:
            self.ax_bottom_force.set_xlim(t_arr[0], t_arr[-1])
            self.ax_bottom_moment.set_xlim(t_arr[0], t_arr[-1])

        if frame is not None:
            self.heat_im.set_data(frame.taxel_normal)

        if self.recorder.recording:
            self._refresh_rec_text()

        return list(self.line_by_axis.values()) + [self.heat_im, self.rec_text]

    def run(self, interval_ms: int = 33):
        # 화면 갱신은 ~30fps로 하되, 그 사이 내부적으로는 목표 샘플레이트(예: 100Hz)만큼
        # 여러 프레임을 미리 생성해 히스토리에 채워 넣음 (실제 센서 스트림과 유사하게)
        self.samples_per_frame = max(1, round(self.sample_rate_hz * interval_ms / 1000))
        self.anim = animation.FuncAnimation(
            self.fig, self._update, interval=interval_ms, blit=False,
            cache_frame_data=False,
        )
        plt.show()


# ----------------------------------------------------------------------------
# 4b. 다중 센서 동시 시각화 (왼팔/오른팔 그리퍼 각 2개 = 총 4채널) + 전단력 벡터장
# ----------------------------------------------------------------------------

class MultiSensorVisualizer:
    """
    로봇팔 2개(왼팔/오른팔) x 그리퍼 핑거 2개 = 촉각 센서 4개를 동시에 시각화.

    각 센서 패널은 imshow(법선력 히트맵) 위에 quiver(전단력 벡터 화살표)를 겹쳐서
    표시합니다 — PaXini 공식 스펙의 "3차원 배열 분포력"(탁셀별 법선+전단 측정)
    개념을 반영한 표현입니다.

    사용법:
        sources = {"L1": ..., "L2": ..., "R1": ..., "R2": ...}  # TactileDataSource 4개
        viz = MultiSensorVisualizer(sources)
        viz.run()
    """

    SENSOR_LAYOUT = [
        # (표시 이름, 키, 행, 열) — 열: 0=왼팔, 1=오른팔 / 행: 핑거1, 핑거2
        ("왼팔 그리퍼 · 핑거1", "L1", 0, 0),
        ("왼팔 그리퍼 · 핑거2", "L2", 1, 0),
        ("오른팔 그리퍼 · 핑거1", "R1", 0, 1),
        ("오른팔 그리퍼 · 핑거2", "R2", 1, 1),
    ]
    QUIVER_STRIDE = 2  # 16x16 탁셀 중 2칸마다 화살표 하나 (너무 빽빽하지 않게)

    def __init__(self, sources: dict, history_sec: float = 5.0, sample_rate_hz: float = 100.0):
        _setup_korean_font()
        required_keys = {"L1", "L2", "R1", "R2"}
        if set(sources.keys()) != required_keys:
            raise ValueError(f"sources는 {required_keys} 키를 모두 가져야 합니다: {list(sources.keys())}")

        self.sources = sources
        self.sample_rate_hz = sample_rate_hz
        n_history = int(history_sec * sample_rate_hz)
        self.t_hist = deque(maxlen=n_history)
        self.fz_hist = {k: deque(maxlen=n_history) for k in sources}

        self.recorders = {k: EpisodeRecorder() for k in sources}
        self.rec_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recordings")

        self.fig = plt.figure(figsize=(13, 9))
        gs = self.fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.85], hspace=0.5, wspace=0.3)
        self.fig.suptitle("촉각 센서 4채널 동시 시각화 — 왼팔/오른팔 그리퍼 (더미 시뮬레이션)")

        self.heat_ims = {}
        self.quivers = {}
        stride = self.QUIVER_STRIDE
        qX, qY = np.meshgrid(np.arange(0, TAXEL_COLS, stride), np.arange(0, TAXEL_ROWS, stride))

        for title, key, row, col in self.SENSOR_LAYOUT:
            ax = self.fig.add_subplot(gs[row, col])
            im = ax.imshow(np.zeros((TAXEL_ROWS, TAXEL_COLS)), vmin=0, vmax=1,
                            cmap="inferno", origin="upper")
            q = ax.quiver(qX, qY, np.zeros_like(qX, dtype=float), np.zeros_like(qY, dtype=float),
                          color="#5DCAA5", scale=4.0, width=0.008, pivot="mid")
            ax.set_title(title, fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
            self.heat_ims[key] = im
            self.quivers[key] = q

        # 힘 히스토리 패널 2개 (아래쪽)
        self.ax_arm = self.fig.add_subplot(gs[2, 0])
        (self.line_left,) = self.ax_arm.plot([], [], color="#185FA5", linewidth=1.4, label="왼팔 (L1+L2)")
        (self.line_right,) = self.ax_arm.plot([], [], color="#D85A30", linewidth=1.4, label="오른팔 (R1+R2)")
        self.ax_arm.set_ylim(-5, 45)
        self.ax_arm.set_xlabel("시간 (s)", fontsize=9)
        self.ax_arm.set_ylabel("Fz 합 (N)", fontsize=9)
        self.ax_arm.set_title("팔별 총 수직력 히스토리", fontsize=10)
        self.ax_arm.legend(fontsize=8, loc="upper right")
        self.ax_arm.grid(alpha=0.25)
        self.ax_arm.tick_params(labelsize=8)

        self.ax_total = self.fig.add_subplot(gs[2, 1], sharex=self.ax_arm)
        (self.line_total,) = self.ax_total.plot([], [], color="#8B5CF6", linewidth=1.4)
        self.ax_total.set_ylim(-5, 90)
        self.ax_total.set_xlabel("시간 (s)", fontsize=9)
        self.ax_total.set_ylabel("총 Fz (N)", fontsize=9)
        self.ax_total.set_title("전체 4센서 총 분산력 히스토리", fontsize=10)
        self.ax_total.grid(alpha=0.25)
        self.ax_total.tick_params(labelsize=8)

        self.rec_text = self.fig.text(0.5, 0.955, "", ha="center", va="center",
                                       fontsize=10, color="#D85A30")
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self._refresh_rec_text()

        self.fig.subplots_adjust(top=0.90)
        self.anim = None
        self.samples_per_frame = 1

    def _refresh_rec_text(self):
        recording = any(r.recording for r in self.recorders.values())
        if recording:
            n = len(next(iter(self.recorders.values())))
            self.rec_text.set_text(f"● 녹화 중 (4채널, 각 {n} 프레임) — 'r' 키로 정지")
        else:
            self.rec_text.set_text("녹화 대기 중 — 'r' 키를 눌러 4채널 동시 녹화 시작")

    def _on_key(self, event):
        if event.key != "r":
            return
        recording = any(r.recording for r in self.recorders.values())
        if not recording:
            for r in self.recorders.values():
                r.start()
            print("[녹화 시작] 4채널 동시")
        else:
            os.makedirs(self.rec_dir, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            for key, rec in self.recorders.items():
                rec.stop()
                csv_path = os.path.join(self.rec_dir, f"episode_{stamp}_{key}.csv")
                rec.export_csv(csv_path)
                try:
                    h5_path = os.path.join(self.rec_dir, f"episode_{stamp}_{key}.h5")
                    rec.export_hdf5(h5_path, TAXEL_ROWS, TAXEL_COLS)
                except RuntimeError as e:
                    print(f"[{key}] HDF5 저장 실패: {e}")
            print(f"[녹화 저장 완료] recordings/episode_{stamp}_(L1,L2,R1,R2).csv/.h5")
        self._refresh_rec_text()

    def _update(self, _frame):
        latest = {}
        t_now = None
        for _ in range(self.samples_per_frame):
            for key, source in self.sources.items():
                frame = source.read()
                latest[key] = frame
                self.recorders[key].add_frame(frame)
                t_now = frame.timestamp
            self.t_hist.append(t_now)
            for key in self.sources:
                self.fz_hist[key].append(latest[key].wrench[2])  # Fz

        stride = self.QUIVER_STRIDE
        for key, frame in latest.items():
            self.heat_ims[key].set_data(frame.taxel_normal)
            shear_sub = frame.taxel_shear[::stride, ::stride]
            self.quivers[key].set_UVC(shear_sub[..., 0], shear_sub[..., 1])

        t_arr = np.array(self.t_hist)
        left_fz = np.array(self.fz_hist["L1"]) + np.array(self.fz_hist["L2"])
        right_fz = np.array(self.fz_hist["R1"]) + np.array(self.fz_hist["R2"])
        total_fz = left_fz + right_fz

        self.line_left.set_data(t_arr, left_fz)
        self.line_right.set_data(t_arr, right_fz)
        self.line_total.set_data(t_arr, total_fz)
        if len(t_arr) > 1:
            self.ax_arm.set_xlim(t_arr[0], t_arr[-1])

        if any(r.recording for r in self.recorders.values()):
            self._refresh_rec_text()

        return (list(self.heat_ims.values()) + list(self.quivers.values())
                + [self.line_left, self.line_right, self.line_total, self.rec_text])

    def run(self, interval_ms: int = 33):
        self.samples_per_frame = max(1, round(self.sample_rate_hz * interval_ms / 1000))
        self.anim = animation.FuncAnimation(
            self.fig, self._update, interval=interval_ms, blit=False,
            cache_frame_data=False,
        )
        plt.show()


# ----------------------------------------------------------------------------
# 5. 실행
# ----------------------------------------------------------------------------

if __name__ == "__main__":
    print("촉각 센서 4채널 동시 시각화 시작 (왼팔/오른팔 그리퍼 각 2개).")
    print("그래프 창에서 'r' 키를 누르면 4채널이 동시에 녹화 시작/정지됩니다.")

    # 같은 그리퍼의 두 핑거는 start_delay_sec를 동일하게 -> 파지 타이밍이 자연히 일치
    # 왼팔/오른팔은 start_delay_sec를 다르게 주어 서로 다른 시점에 파지하도록 구성
    sources = {
        "L1": DummyTactileSource(sample_rate_hz=100.0, seed=1, start_delay_sec=0.0),
        "L2": DummyTactileSource(sample_rate_hz=100.0, seed=2, start_delay_sec=0.0),
        "R1": DummyTactileSource(sample_rate_hz=100.0, seed=3, start_delay_sec=2.4),
        "R2": DummyTactileSource(sample_rate_hz=100.0, seed=4, start_delay_sec=2.4),
    }
    viz = MultiSensorVisualizer(sources, history_sec=5.0, sample_rate_hz=100.0)
    viz.run(interval_ms=33)

    # 참고: 센서 1개만 테스트하고 싶다면 아래처럼 기존 단일 센서 시각화도 그대로 사용 가능:
    #   source = DummyTactileSource(sample_rate_hz=100.0, seed=42)
    #   viz = TactileVisualizer(source, history_sec=5.0, sample_rate_hz=100.0)
    #   viz.run(interval_ms=33)
