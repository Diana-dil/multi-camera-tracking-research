import runpy
from pathlib import Path

def test_identity_camera_slots_and_local_id_namespacing():
    namespace = runpy.run_path(str(Path(__file__).with_name('identity_diagnostic.py')))
    namespace['checks']()
