"""Local prototype inference. Archived research artifacts are never modified."""
from pathlib import Path
import base64,binascii,hashlib,io,json,math,sys,threading,time,wave
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
PACKAGE=ROOT/'research'
sys.path.insert(0,str(PACKAGE))
from src import coda_v5_models as models,coda_v5_features as features,coda_v6_models as full_models

FIELDS=models.CLINICAL

def screening_category(score,threshold):
    return 'research_screening_positive' if score>=threshold else 'research_screening_negative'

def screening_guidance(flagged):
    return dict(
        heading='Skrining riset, bukan diagnosis',
        limitation='Hasil positif tidak memastikan TB. Hasil negatif tidak menyingkirkan TB. Pemotongan audio berbasis energi dan pengukuran telepon belum tervalidasi setara dengan data pelatihan.',
        next_step='Konsultasi ke dokter/Puskesmas dianjurkan, terlepas dari hasil skrining.',
        testing='Tenaga kesehatan dapat menentukan pemeriksaan lebih lanjut, termasuk tes molekuler dahak bila sesuai.',
        symptoms='Batuk menetap, demam, keringat malam, atau penurunan berat badan perlu diperiksa tanpa bergantung pada skor.',
        source_url='https://www.who.int/news-room/questions-and-answers/item/systematic-screening-for-tb',
        source_label='WHO: skrining TB dan pemeriksaan lanjutan')

def read_wav(encoded):
    if not isinstance(encoded,str) or len(encoded)>8_000_000:raise ValueError('Audio exceeds the size limit. Use a recording up to 30 seconds.')
    try:
        payload=base64.b64decode(encoded,validate=True)
        with wave.open(io.BytesIO(payload)) as w:
            sr=w.getframerate();frames=w.getnframes()
            if w.getnchannels()!=1 or w.getsampwidth()!=2 or w.getcomptype()!='NONE':raise ValueError('Audio must be mono 16-bit PCM WAV.')
            if not 8000<=sr<=96000 or not .25<=frames/sr<=30:raise ValueError('Audio must last 0.25–30 seconds at a supported sample rate.')
            data=w.readframes(frames)
        if len(data)!=frames*2:raise ValueError('This audio file is incomplete.')
        x=np.frombuffer(data,dtype='<i2').astype(np.float32)/32768
    except (wave.Error,EOFError,binascii.Error) as exc:raise ValueError('We could not read this WAV. Choose another file or record again.') from exc
    if not np.isfinite(x).all() or float(np.sqrt(np.mean(x*x)))<.001:raise ValueError('Audio is too quiet or empty. Record your cough again, closer to your phone.')
    if float(np.mean(abs(x)>=.999))>.05:raise ValueError('Audio is distorted. Move your phone a little farther away and record again.')
    return x,sr

def segment_audio(x,sr):
    """Energy windows are a prototype, not a medically validated cough detector."""
    import librosa
    from scipy.signal import find_peaks
    x=librosa.resample(x,orig_sr=sr,target_sr=16000) if sr!=16000 else x
    x=np.asarray(x,np.float32)
    if len(x)<=9600:return [x[:8000]],len(x)/16000
    hop=160;window=320
    rms=np.array([np.sqrt(np.mean(x[i:i+window]**2)) for i in range(0,len(x)-window+1,hop)])
    cutoff=max(.002,float(rms.max())*.15)
    peaks,_=find_peaks(rms,height=cutoff,distance=65,prominence=max(.001,float(rms.max())*.10))
    if not len(peaks):peaks=np.array([int(rms.argmax())])
    peaks=sorted(sorted(peaks,key=lambda i:rms[i],reverse=True)[:12])
    clips=[]
    for peak in peaks:
        # shortcut: energy onset approximates prepared CODA crops; validate real recordings before clinical use.
        onset=int(peak)
        while onset>0 and peak-onset<30 and rms[onset-1]>max(cutoff,rms[peak]*.20):onset-=1
        start=max(0,onset*hop-160)
        clips.append(x[start:start+8000])
    return clips,len(x)/16000

def validate_pulse(pulse):
    if not isinstance(pulse,dict):raise ValueError('Measure your pulse first.')
    bpm=pulse.get('bpm')
    if isinstance(bpm,bool) or not isinstance(bpm,(int,float)) or not math.isfinite(bpm) or not 45<=bpm<=220:raise ValueError('Pulse is missing or outside the prototype range (45–220 BPM).')
    source=pulse.get('source')
    if source not in ['camera','manual','demo']:raise ValueError('Unknown pulse measurement source.')
    if source=='camera':
        try:valid=pulse.get('quality_passed') is True and float(pulse.get('capture_seconds',0))>=25 and int(pulse.get('good_windows',0))>=3
        except (ValueError,TypeError):valid=False
        if not valid:raise ValueError('Pulse quality is insufficient. Please measure again.')
    return float(bpm),source

def validate_clinical(values):
    if not isinstance(values,dict) or set(values)!=set(FIELDS):raise ValueError('Lengkapi semua isian kesehatan.')
    result={}
    for name in FIELDS:
        value=values[name]
        if value is None and name in {'height','weight','temperature'}:
            result[name]=np.nan;continue
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
            raise ValueError('Isian kesehatan harus berupa angka terukur atau pilihan tidak tahu.')
        if name=='age':valid=18<=value<=100 and float(value).is_integer()
        elif name=='reported_cough_dur':valid=0<=value<=3650 and float(value).is_integer()
        elif name=='height':valid=100<=value<=230
        elif name=='weight':valid=25<=value<=250
        elif name=='temperature':valid=34<=value<=42
        else:valid=value in (0,1)
        if not valid:raise ValueError('Periksa rentang umur, hasil ukur, durasi batuk, dan pilihan jawaban.')
        result[name]=float(value)
    kinds=[result[name] for name in ('tb_prior_Pul','tb_prior_Extrapul','tb_prior_Unknown')]
    if (result['tb_prior']==0 and any(kinds)) or (result['tb_prior']==1 and
        (not any(kinds) or (kinds[2] and (kinds[0] or kinds[1])))):
        raise ValueError('Jenis TB sebelumnya tidak sesuai dengan jawaban riwayat TB.')
    return result

class Predictor:
    def __init__(self,bundle_dir=None,device='cpu'):
        self.phase='Menyiapkan model lokal';self.error=None;self.ready=False
        self.lock=threading.Lock();self.bundle_dir=Path(bundle_dir) if bundle_dir else PACKAGE/'.local/models/active_full'
        self.bundle=None;self.manifest=None;self.net=None;self.cache={};self.device=device

    def status(self):return dict(ready=self.ready,phase=self.phase,error=self.error,
        model='BEATs + clinical CatBoost blend · fold-zero research',
        inference=('ZeroGPU' if self.device=='cuda' else 'CPU')+', satu peserta per prediksi',clinical_validation=False)

    def initialize(self):
        self.ready=False
        try:
            import joblib,torch
            path=self.bundle_dir/'bundle.joblib'
            manifest=json.loads((self.bundle_dir/'manifest.json').read_text(encoding='utf-8'))
            expected=FIELDS+['heart_rate']
            if (manifest.get('format')!=1 or manifest.get('candidate_id')!='full_blend_equal' or
                manifest.get('selected_fold')!=0 or not isinstance(manifest.get('protocol_fingerprint'),str) or
                len(manifest['protocol_fingerprint'])!=64 or
                manifest.get('audio_inputs')!=['beats'] or manifest.get('clinical_fields')!=expected):
                raise ValueError('Full model manifest contract mismatch.')
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            if digest!=manifest.get('export_sha256') or digest!=(self.bundle_dir/'bundle.sha256').read_text().strip():
                raise ValueError('Full model checksum mismatch.')
            self.phase='Memeriksa kontrak model'
            bundle=joblib.load(path)
            candidate=bundle['candidate']
            if (candidate.get('id')!='full_blend_equal' or candidate.get('audio')!=['beats'] or
                candidate.get('clinical')!=expected or bundle['model']['candidate']!=candidate or
                candidate.get('family')!='weighted_blend' or
                not isinstance(bundle['thresholds'],dict) or
                not all(isinstance(t,(int,float)) and math.isfinite(t) and 0<=t<=1 for t in bundle['thresholds'].values()) or
                'sensitivity90' not in bundle['thresholds']):
                raise ValueError('Full model bundle contract mismatch.')
            self.cfg=json.loads((Path(__file__).resolve().parent/'runtime_config.json').read_text())
            self.cfg.update(package_root=str(PACKAGE),cpu_threads=4)
            torch.set_num_threads(4)
            self.phase='Memeriksa aset BEATs';features.verify_assets(PACKAGE,{
                'src/vendor_beats/BEATs.py','src/vendor_beats/backbone.py',
                'src/vendor_beats/modules.py','src/vendor_beats/LICENSE',self.cfg['beats_checkpoint']})
            self.phase='Memuat encoder audio';self.net=features.load_beats(self.cfg,self.device)
            self.bundle=bundle;self.manifest=manifest
            self.phase='Model riset siap';self.error=None;self.ready=True
        except Exception:
            import traceback
            traceback.print_exc();self.error='Model tidak tersedia. Periksa berkas privat dan terminal server.';self.phase='Model tidak tersedia'

    @staticmethod
    def table(bag,bpm,clinical):
        return pd.DataFrame([dict(clinical,heart_rate=bpm,_bag_beats=bag)],index=['mvp_session'])

    def score(self,table):
        raw=float(full_models.predict_raw(self.bundle['model'],table)[0])
        if not math.isfinite(raw):raise RuntimeError('Model returned an invalid raw score.')
        probability=float(self.bundle['calibrator'].predict([raw])[0])
        if not math.isfinite(probability):raise RuntimeError('Model returned an invalid calibrated score.')
        return raw,float(np.clip(probability,0,1))

    def analyze(self,request):
        if not self.ready:raise RuntimeError('Model tidak tersedia.')
        if request.get('stage')!='questionnaire':raise ValueError('Tahap pemeriksaan tidak dikenal.')
        clinical=validate_clinical(request.get('clinical'))
        bpm,source=validate_pulse(request.get('pulse'))
        x,sr=read_wav(request.get('audio'))
        started=time.perf_counter();digest=hashlib.sha256();digest.update(memoryview(x));digest.update(str(sr).encode());key=digest.hexdigest()
        if key in self.cache:bag,seconds,nclips=self.cache[key]
        else:
            clips,seconds=segment_audio(x,sr)
            bag=features.embed_batch(self.net,clips,self.cfg,self.device);nclips=len(clips)
            if len(self.cache)>=4:self.cache.pop(next(iter(self.cache)))
            self.cache[key]=(bag,seconds,nclips)
        raw,score=self.score(self.table(bag,bpm,clinical))
        threshold=float(self.bundle['thresholds']['sensitivity90']);flagged=score>=threshold
        return dict(stage='questionnaire',score=score,raw_score=raw,threshold=threshold,above_threshold=flagged,
            category=screening_category(score,threshold),threshold_policy='sensitivity90',
            candidate='full_blend_equal',model_family='BEATs + clinical CatBoost blend',
            model_version='full_blend_equal:fold0:'+self.manifest['protocol_fingerprint'][:12],
            title='Skrining riset positif' if flagged else 'Skrining riset negatif',
            message='Hasil ini bukan diagnosis. Konsultasi ke dokter/Puskesmas dianjurkan.',
            guidance=screening_guidance(flagged),
            demo=source=='demo' or request.get('audio_source')=='demo',pulse_source=source,
            audio_seconds=round(seconds,2),audio_windows=nclips,elapsed_seconds=round(time.perf_counter()-started,2),
            inference=('ZeroGPU' if self.device=='cuda' else 'CPU')+' pointwise',validated_for_clinical_use=False)
