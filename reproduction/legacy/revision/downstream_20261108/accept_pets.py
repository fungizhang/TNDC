from common import *
import subprocess,sys
f=HERE/'inputs/pets_test.parquet'
assert f.stat().st_size==412654113
assert sha(f)=='0997d4744ee6740e96f17f56b40b97c70076a4e4dad565bc63d0ffd03906f754'
subprocess.run([sys.executable,str(HERE/'prepare_tests.py')],check=True)
assert (HERE/'inputs/OxfordPets_test.json').exists()
save(HERE/'pets_transfer_verified.json',dict(size=f.stat().st_size,sha256=sha(f),status='ready'))
print('PETS_UPLOAD_VERIFIED_AND_TEST_READY')
