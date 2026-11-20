"""Scientific invariants and end-to-end checks for the hypothesis experiment."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
from PIL import Image
import tifffile

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('hypotheses', ROOT/'scripts/qpi_hypothesis_test.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class HypothesisTests(unittest.TestCase):
    def test_uniform_phase_has_no_spatial_contrast(self):
        outputs, _ = module.render(np.full((32,32),1.7), .3)
        for a in outputs:
            np.testing.assert_allclose(a, .09, atol=1e-6)

    def test_opd_and_phase_are_equivalent_at_same_phase_span(self):
        a=np.arange(4096,dtype=np.uint16).reshape(64,64)
        phase_span=2*np.pi*100/550
        p=module.scaled_phase(a,phase_span)
        lo,hi=module.limits(a)
        opd=(a.astype(float)-np.median(a))*100/(hi-lo)
        np.testing.assert_allclose(p,2*np.pi*opd/550,atol=1e-6)

    def test_directional_integration_preserves_sign_and_known_mode(self):
        n=128
        k=2*np.pi*4/n
        phase=np.broadcast_to(np.sin(k*np.arange(n)),(n,n)).astype(np.float32)
        derivative=np.broadcast_to(k*np.cos(k*np.arange(n)),(n,n)).astype(np.float32)
        reg=.0001
        expected=phase*k*k/(k*k+(2*np.pi*reg)**2)
        recovered=module.integrate_direction(derivative,'x',reg)
        np.testing.assert_allclose(recovered,expected,atol=2e-6)
        recovered_y=module.integrate_direction(derivative.T,'y',reg)
        np.testing.assert_allclose(recovered_y,expected.T,atol=2e-6)

    def test_wrapped_field_is_invariant_to_integer_cycles(self):
        phase=np.linspace(-12,12,1024).reshape(32,32)
        a,_=module.render(phase,.3)
        b,_=module.render(np.angle(np.exp(1j*phase)),.3)
        for x,y in zip(a,b): np.testing.assert_allclose(x,y,atol=1e-6)

    def test_sideband_finds_known_offaxis_carrier(self):
        y,x=np.mgrid[:128,:128]
        # Distinct carrier with slowly varying object phase.
        phase=.12*np.sin(2*np.pi*y/128)
        hologram=2+2*np.cos(2*np.pi*(.125*x+.0625*y)+phase)
        with tempfile.TemporaryDirectory() as folder:
            recovered,report=module.sideband(hologram,.03,.03,None,Path(folder))
        np.testing.assert_allclose(report['carrier_cycles_per_pixel'],[.125,.0625],atol=1e-7)
        self.assertGreater(np.corrcoef(recovered.ravel(),phase.ravel())[0,1],.99)
        self.assertFalse(report['carrier_verified'])

    def test_all_submission_commands_and_portable_outputs(self):
        import sys
        y,x=np.mgrid[:96,:96]
        q=np.uint16(15000+3000*np.sin(2*np.pi*x/24)+2000*np.cos(2*np.pi*y/32)
                    +1000*np.cos(2*np.pi*(.125*x+.0625*y)))
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            source=root/'source.tif'
            tifffile.imwrite(source,q)
            original=source.read_bytes()
            run=root/'results'
            env=dict(os.environ,PYTHON=sys.executable,PROJECT_DIR=str(ROOT),
                     CROP_FILE=str(source),RUN_DIR=str(run))
            result=subprocess.run(['bash',str(ROOT/'scripts/run_qpi_hypotheses_body.sh')],
                                  env=env,capture_output=True,text=True,timeout=240)
            self.assertEqual(result.returncode,0,result.stdout+'\n'+result.stderr)
            folders=list(run.glob('H*'))
            self.assertEqual(len(folders),9)
            self.assertEqual(source.read_bytes(),original)
            for folder in folders:
                report=json.loads((folder/'parameters.json').read_text())
                self.assertEqual(report['shape'],[96,96])
                self.assertFalse(report['hypothesis_identified'])
                self.assertEqual(len(report['regions']),5)
                inputs=list((folder/'spaghetti_inputs').glob('*.png'))
                self.assertEqual(len(inputs),2)
                for f in inputs:
                    with Image.open(f) as im:
                        self.assertEqual(im.size,(96,96))
                        self.assertEqual(im.mode,'RGB')
                for f in folder.rglob('*.png'):
                    with Image.open(f) as im: im.verify()
                self.assertFalse(list(folder.rglob('*.tif')))
                self.assertFalse(list(folder.rglob('*.tiff')))
            repeat=subprocess.run(['bash',str(ROOT/'scripts/run_qpi_hypotheses_body.sh')],
                                  env=env,capture_output=True,text=True,timeout=30)
            self.assertNotEqual(repeat.returncode,0)


if __name__=='__main__': unittest.main()
