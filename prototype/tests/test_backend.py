"""Input, artifact and score contracts for the local research model."""
from pathlib import Path
import base64,csv,io,json,math,sys,tempfile,unittest,wave
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from inference import (Predictor,PACKAGE,read_wav,segment_audio,validate_pulse,
                       validate_clinical,screening_category,screening_guidance,full_models)

CLINICAL=dict(age=35,sex=0,height=None,weight=60,reported_cough_dur=14,tb_prior=0,
              tb_prior_Pul=0,tb_prior_Extrapul=0,tb_prior_Unknown=0,hemoptysis=0,
              temperature=None,weight_loss=0,smoke_lweek=0,fever=0,night_sweats=0)

def wav(x,channels=1,sr=16000):
    b=io.BytesIO()
    with wave.open(b,'wb') as w:
        w.setnchannels(channels);w.setsampwidth(2);w.setframerate(sr)
        w.writeframes(np.asarray(x,dtype='<i2').tobytes())
    return base64.b64encode(b.getvalue()).decode()

class BoundaryTests(unittest.TestCase):
    def test_follow_up_both_categories(self):
        for positive in (False,True):
            advice=screening_guidance(positive)
            self.assertIn('dokter/Puskesmas',advice['next_step'])
            self.assertIn('Hasil negatif tidak menyingkirkan TB',advice['limitation'])
            self.assertTrue(advice['source_url'].startswith('https://www.who.int/'))

    def test_threshold_equality(self):
        self.assertEqual(screening_category(.2,.2),'research_screening_positive')
        self.assertEqual(screening_category(.199999,.2),'research_screening_negative')

    def test_invalid_audio(self):
        for value in (wav(np.zeros(16000)),wav(np.ones(16000)*32767),
                      wav(np.ones(32000)*1000,channels=2),'not-base64',None):
            with self.subTest(value=str(value)[:20]),self.assertRaises(ValueError):read_wav(value)
        x,sr=read_wav(wav(np.sin(np.arange(16000)/16)*5000))
        clips,seconds=segment_audio(x,sr)
        self.assertEqual(seconds,1);self.assertTrue(1<=len(clips)<=12)
        self.assertTrue(all(0<len(clip)<=8000 for clip in clips))

    def test_invalid_pulse(self):
        for value in (None,{},dict(bpm=0,source='manual'),dict(bpm=True,source='manual'),
                      dict(bpm=float('nan'),source='manual'),dict(bpm=78,source='camera')):
            with self.subTest(value=value),self.assertRaises(ValueError):validate_pulse(value)
        self.assertEqual(validate_pulse(dict(bpm=78,source='camera',quality_passed=True,
                                             capture_seconds=30,good_windows=3)),(78,'camera'))

    def test_full_clinical_inputs(self):
        parsed=validate_clinical(CLINICAL)
        self.assertEqual(set(parsed),set(CLINICAL))
        self.assertTrue(math.isnan(parsed['height']) and math.isnan(parsed['temperature']))
        self.assertEqual(parsed['weight'],60)
        self.assertEqual(validate_clinical(dict(CLINICAL,tb_prior=1,tb_prior_Pul=1))['tb_prior_Pul'],1)
        self.assertEqual(validate_clinical(dict(CLINICAL,tb_prior=1,tb_prior_Unknown=1))['tb_prior_Unknown'],1)
        for bad in ({},dict(CLINICAL,unexpected=0),dict(CLINICAL,age=17),
                    dict(CLINICAL,age=35.5),dict(CLINICAL,sex=True),
                    dict(CLINICAL,weight=float('nan')),dict(CLINICAL,temperature=0),
                    dict(CLINICAL,height=''),dict(CLINICAL,tb_prior=1),
                    dict(CLINICAL,tb_prior_Pul=1),
                    dict(CLINICAL,tb_prior=1,tb_prior_Pul=1,tb_prior_Unknown=1)):
            with self.subTest(bad=bad),self.assertRaises(ValueError):validate_clinical(bad)

    def test_old_stage_rejected(self):
        model=Predictor();model.ready=True
        with self.assertRaises(ValueError):model.analyze(dict(stage='initial'))

    def test_bad_export_fails_before_joblib(self):
        with tempfile.TemporaryDirectory() as directory:
            target=Path(directory)
            source=PACKAGE/'.local/models/active_full/manifest.json'
            if not source.is_file():self.skipTest('Private manifest absent: cannot test corrupt export')
            (target/'manifest.json').write_bytes(source.read_bytes())
            (target/'bundle.sha256').write_text(json.loads(source.read_text())['export_sha256'])
            (target/'bundle.joblib').write_bytes(b'corrupt')
            with patch('joblib.load') as load,patch('traceback.print_exc'):
                model=Predictor(target);model.initialize()
            load.assert_not_called()
            self.assertFalse(model.status()['ready'])
            with self.assertRaises(RuntimeError):model.analyze(dict(stage='questionnaire'))

    def test_real_embedding_parity(self):
        if not (PACKAGE/'.local/models/active_full/bundle.joblib').is_file():
            self.skipTest('Private export absent: real-model parity unavailable')
        rows=csv.DictReader((PACKAGE.parent/'data/dataset-audit/local-full/solicited_training_manifest_with_review_flags.csv').open(encoding='utf-8'))
        sample=next(rows)
        audio=base64.b64encode((PACKAGE.parent/'data/dataset/dataset'/sample['path']).read_bytes()).decode()
        model=Predictor();model.initialize();self.assertTrue(model.ready,model.error)
        request=dict(stage='questionnaire',pulse=dict(bpm=78,source='manual'),audio=audio,
                     audio_source='user',clinical=CLINICAL)
        result=model.analyze(request)
        bag=model.cache[next(iter(model.cache))][0]
        table=model.table(bag,78,validate_clinical(CLINICAL))
        raw=float(full_models.predict_raw(model.bundle['model'],table)[0])
        score=float(np.clip(model.bundle['calibrator'].predict([raw])[0],0,1))
        self.assertEqual((result['raw_score'],result['score']),(raw,score))
        self.assertEqual(result['category'],screening_category(score,result['threshold']))
        self.assertEqual(result['threshold_policy'],'sensitivity90')
        self.assertEqual(result['model_version'][-12:],model.manifest['protocol_fingerprint'][:12])
        self.assertEqual(result['score'],model.analyze(request)['score'])

if __name__=='__main__':unittest.main()
