"""
tactile_io.py
=============
- EpisodeRecorder: 촉각 데이터 프레임들을 모았다가 CSV/HDF5로 저장
- SerialTactileSource: 실제 센서(UART) 연결용 뼈대. 프로토콜 파싱은 TODO.
"""

import csv
import time

import numpy as np

try:
    import h5py
except ImportError:
    h5py = None

try:
    import serial
except ImportError:
    serial = None

from tactile_types import TactileFrame, TactileDataSource
from tactile_calibration import apply_calibration


# ----------------------------------------------------------------------------
# 에피소드 녹화 / 저장
# ----------------------------------------------------------------------------

class EpisodeRecorder:
    """
    촉각 데이터 프레임을 모아뒀다가 CSV(가벼운 확인용) 또는
    HDF5(전체 데이터, 학습 파이프라인용)로 내보냄.

    사용 예:
        rec = EpisodeRecorder()
        rec.start()
        ... 매 프레임마다 rec.add_frame(frame) 호출 ...
        rec.stop()
        rec.export_csv("episode_001.csv")
        rec.export_hdf5("episode_001.h5", taxel_rows=16, taxel_cols=16)
    """

    def __init__(self):
        self._frames = []
        self.recording = False

    def start(self):
        self._frames = []
        self.recording = True

    def stop(self):
        self.recording = False

    def add_frame(self, frame: TactileFrame):
        if self.recording:
            self._frames.append(frame)

    def __len__(self):
        return len(self._frames)

    def export_csv(self, path: str) -> str:
        """Fx..Tz 시계열만 CSV로 저장 (탁셀 배열은 용량 때문에 제외 - HDF5 사용 권장)."""
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "Fx", "Fy", "Fz", "Tx", "Ty", "Tz"])
            for frame in self._frames:
                writer.writerow([frame.timestamp, *frame.wrench.tolist()])
        return path

    def export_hdf5(self, path: str, taxel_rows: int, taxel_cols: int) -> str:
        """타임스탬프 + wrench + 탁셀 법선력/전단력 벡터장 전체를 HDF5로 저장.
        HDF5/LeRobot 기반 학습 파이프라인에 바로 이어붙일 수 있는 구조."""
        if h5py is None:
            raise RuntimeError("h5py가 설치되어 있지 않습니다: pip install h5py --break-system-packages")

        n = len(self._frames)
        timestamps = np.array([f.timestamp for f in self._frames], dtype=np.float64)
        wrenches = (np.stack([f.wrench for f in self._frames])
                    if n else np.zeros((0, 6)))
        taxel_normal = (np.stack([f.taxel_normal for f in self._frames])
                        if n else np.zeros((0, taxel_rows, taxel_cols)))
        taxel_shear = (np.stack([f.taxel_shear for f in self._frames])
                       if n else np.zeros((0, taxel_rows, taxel_cols, 2)))

        with h5py.File(path, "w") as h5f:
            h5f.create_dataset("timestamp", data=timestamps)
            h5f.create_dataset("wrench", data=wrenches)                              # (n, 6)
            h5f.create_dataset("taxel_normal", data=taxel_normal, compression="gzip")  # (n, rows, cols)
            h5f.create_dataset("taxel_shear", data=taxel_shear, compression="gzip")    # (n, rows, cols, 2)
            h5f.attrs["wrench_axis_order"] = "Fx,Fy,Fz,Tx,Ty,Tz"
            h5f.attrs["taxel_shear_axis_order"] = "fx,fy"
            h5f.attrs["n_frames"] = n
        return path


# ----------------------------------------------------------------------------
# 실제 센서 연결용 뼈대 (C 참조 구현 도착 후 _parse_frame()만 채우면 됨)
# ----------------------------------------------------------------------------

class SerialTactileSource(TactileDataSource):
    """
    UART로 연결된 실제 PX-6AX GEN3 센서용 데이터 소스.

    !! _read_one_frame_bytes() / _parse_frame() 은 아직 미완성입니다 !!
    C 참조 구현(UART 예제)의 실제 바이트 프로토콜(헤더, 프레임 길이, 체크섬,
    엔디안, 스케일 등)을 확인한 뒤 채워야 합니다. 지금은 구조만 잡아둔 상태이며,
    현재는 항상 0으로 채운 더미 프레임을 반환합니다 (배선/포트 연결 테스트용).

    사용법:
        from tactile_calibration import load_calibration_json
        calib = load_calibration_json("zero_calib.json")   # 선택사항
        source = SerialTactileSource(port="/dev/ttyUSB0", baud=921600,
                                      taxel_rows=16, taxel_cols=16,
                                      calibration=calib)
        frame = source.read()
    """

    def __init__(self, port: str, baud: int, taxel_rows: int, taxel_cols: int,
                 calibration=None, timeout: float = 1.0):
        if serial is None:
            raise RuntimeError("pyserial이 설치되어 있지 않습니다: pip install pyserial --break-system-packages")

        self.taxel_rows = taxel_rows
        self.taxel_cols = taxel_cols
        self.calibration = calibration  # tactile_calibration.CalibrationData 또는 None
        self._t0 = time.time()

        self.ser = serial.Serial(port=port, baudrate=baud, timeout=timeout)

    def close(self):
        if self.ser.is_open:
            self.ser.close()

    def read(self) -> TactileFrame:
        raw_bytes = self._read_one_frame_bytes()
        raw_wrench, raw_taxel_normal, raw_taxel_shear = self._parse_frame(raw_bytes)

        if self.calibration is not None:
            # 주의: 전단력 벡터장(taxel_shear)에 대한 보정은 아직 구현하지 않았습니다.
            # (실제 캘리브레이션 파일의 전단 채널 스펙 확인 후 추가 필요) - 지금은 통과만 시킴.
            wrench, taxel_normal = apply_calibration(self.calibration, raw_wrench, raw_taxel_normal)
        else:
            wrench, taxel_normal = raw_wrench, raw_taxel_normal
        taxel_shear = raw_taxel_shear

        return TactileFrame(timestamp=time.time() - self._t0, wrench=wrench,
                             taxel_normal=taxel_normal, taxel_shear=taxel_shear)

    # -- 아래 두 메서드가 C 참조 구현을 보고 실제로 채워야 할 부분 -----------------

    def _read_one_frame_bytes(self) -> bytes:
        """
        시리얼 포트에서 프레임 하나 분량의 바이트를 읽어옴.
        TODO: 실제 프레임 구분자(헤더 바이트, 길이 필드 등)에 맞춰 구현.
        지금은 ASCII 개행 구분 프로토콜이라고 가정한 placeholder.
        """
        return self.ser.readline()

    def _parse_frame(self, raw: bytes):
        """
        TODO: 실제 바이트 구조에 맞춰 파싱 구현.
        예상 가능한 형태 (C 참조 구현 확인 후 결정):
          - ASCII CSV: b"0.12,-0.03,15.20,0.01,-0.02,0.04,...\\n"
              -> raw.decode().split(',')로 파싱 후 float 변환
          - 바이너리: struct.unpack('<6f', header_제거된_bytes) 형태로
              float32 리틀엔디안 배열 디코딩, 탁셀 법선/전단 값은 그 뒤에 이어붙은 배열
          - 탁셀당 전단력(2축)까지 나오는지, 법선력만 나오는지는 PaXini "3차원 배열
            분포력" 옵션 포함 여부에 따라 다를 수 있음 (번들 문서에서 확인 필요)

        지금은 구조 확인용으로 0으로 채운 배열을 반환.
        """
        wrench = np.zeros(6, dtype=np.float64)
        taxel_normal = np.zeros((self.taxel_rows, self.taxel_cols), dtype=np.float64)
        taxel_shear = np.zeros((self.taxel_rows, self.taxel_cols, 2), dtype=np.float64)
        return wrench, taxel_normal, taxel_shear
