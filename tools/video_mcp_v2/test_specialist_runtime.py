"""CPU adapter smoke with tiny random local weights, no downloads or benchmark data.
Run using .specialist-venv/bin/python, not the MCP environment.
"""
import os
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from specialist_inference import run
from sam3_stage import file_sha256


# Specialist inference runs in its own environment (setup.sh --specialists), not the server venv.
SPECIALIST_PYTHON=Path(os.environ.get('VR_SPECIALIST_PYTHON',Path(__file__).resolve().parent/'.specialist-venv/bin/python'))


class RuntimeTests(unittest.TestCase):
    def test_local_image_model_inference(self):
        try:
            from transformers import ViTConfig,ViTForImageClassification,ViTImageProcessor
        except ImportError:
            if not SPECIALIST_PYTHON.is_file():
                self.skipTest('No specialist environment; run tools/video_mcp_v2/setup.sh --specialists')
            result=subprocess.run([str(SPECIALIST_PYTHON),'-m','unittest',
                'test_specialist_runtime.RuntimeTests.test_local_image_model_inference'],
                cwd=Path(__file__).resolve().parent,capture_output=True,text=True,timeout=600)
            self.assertEqual(result.returncode,0,result.stderr[-3000:])
            return
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);model=root/'model';model.mkdir();output=root/'output';output.mkdir()
            config=ViTConfig(image_size=32,patch_size=16,num_channels=3,hidden_size=16,
                num_hidden_layers=1,num_attention_heads=2,intermediate_size=32,num_labels=2)
            ViTForImageClassification(config).save_pretrained(model,safe_serialization=True)
            ViTImageProcessor(size={'height':32,'width':32}).save_pretrained(model)
            video=root/'clip.mp4'
            subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc=size=32x32:rate=10:duration=1',
                '-c:v','libx264','-pix_fmt','yuv420p','-threads','1',str(video)],capture_output=True,check=True)
            request=dict(source_sha256=file_sha256(video),model=dict(local_path=str(model),
                files_sha256={p.name:file_sha256(p) for p in model.iterdir()},capability='object_state',pipeline='image-classification'),
                frame_indices=[0,2],interval_seconds=[0,.2])
            run(str(video),request,output)
            manifest=json.loads((output/'manifest.json').read_text());self.assertEqual(manifest['status'],'complete')
            self.assertEqual(len(json.loads((output/'predictions.json').read_text())),2)


if __name__=='__main__':unittest.main()
