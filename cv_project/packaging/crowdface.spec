# CrowdFace 앱 exe 빌드 (GPU판, 폴더째 배포)
#   cd cv_project && .venv\Scripts\pyinstaller packaging\crowdface.spec --noconfirm
#   → dist\CrowdFace\CrowdFace.exe  (+ _internal 폴더: torch CUDA·모델·src)
# 구조: crowd_alarm.py 등은 ROOT = 파일 위치의 두 단계 위 폴더로 models/·refs/를 찾으므로,
#       .py 원본을 _internal/src/ 에 그대로 두고(모델은 _internal/models/) app.py가 실행 중에 불러온다.
#       의존 패키지는 찾게 하되(hiddenimports), 같은 모듈이 PYZ 안에 들어가면 ROOT가 어긋나서 PYZ에서는 뺀다.
import pathlib
from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

P = pathlib.Path(SPECPATH).parent                     # cv_project
RUNTIME = ["crowd_alarm", "alarm_addons", "head_track", "abnormal", "box_track", "homography", "foot_calib",
           "fuse_count", "hybrid_count", "crowd_flow", "tune_infer", "cvio"]

datas = [(str(P / "src" / f"{m}.py"), "src") for m in RUNTIME]
datas += [(str(P / "models/head_general_m.pt"), "models"), (str(P / "models/yolo11n.pt"), "models"),
          (str(P / "refs/DM-Count/models.py"), "refs/DM-Count"),
          (str(P / "refs/DM-Count/pretrained_models/model_qnrf.pth"), "refs/DM-Count/pretrained_models")]
datas += [(str(P / "docs/사용설명서.md"), "docs")] + [(str(f), "docs/figs/manual") for f in sorted((P / "docs/figs/manual").glob("*.png"))]   # 앱의 '사용 설명서' 탭
binaries, hidden = [], list(RUNTIME) + collect_submodules("ultralytics") + ["scipy.optimize", "torchvision", "csv", "argparse"]
for pkg in ["gradio", "gradio_client", "safehttpx", "groovy", "imageio_ffmpeg"]:
    d, b, h = collect_all(pkg); datas += d; binaries += b; hidden += h
datas += collect_data_files("ultralytics")
# torchvision의 C 확장(_C_stable.pyd: NMS 등)은 import가 아니라 load_library로 불러서 PyInstaller가 못 찾음 → 직접 넣기
import torchvision as _tv
_tvd = pathlib.Path(_tv.__file__).parent
binaries += [(str(f), "torchvision") for f in list(_tvd.glob("*.pyd")) + list(_tvd.glob("*.dll"))]

a = Analysis([str(P / "src/app.py")], pathex=[str(P / "src")], binaries=binaries, datas=datas,
             hiddenimports=hidden, excludes=["matplotlib.tests", "tkinter"],
             module_collection_mode={"gradio": "py", "gradio_client": "py"})
a.pure = [x for x in a.pure if x[0] not in RUNTIME]   # src 모듈은 _internal/src/*.py 원본으로만
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="CrowdFace", console=True, upx=False)
coll = COLLECT(exe, a.binaries, a.datas, upx=False, name="CrowdFace")
