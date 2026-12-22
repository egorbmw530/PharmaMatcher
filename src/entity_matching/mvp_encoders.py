"""Local frozen E5 ONNX and optional SapBERT; at most one resident backbone."""
import gc
import json
from pathlib import Path
import numpy as np
from .integrity import normalize_name, sha256_file

class OfflineEncoders:
    def __init__(self, bundle):
        self.bundle = Path(bundle)
        self.kind = None
        self.encoder = None
        self.tokenizer = None

    def close(self):
        if self.kind == 'sapbert':
            self.encoder.close()
        self.encoder = self.tokenizer = self.kind = None
        gc.collect()

    def encode(self, texts, kind):
        texts = [normalize_name(t) for t in texts]
        if kind != self.kind:
            self.close()
            if kind == 'sapbert':
                from .sapbert_local import LocalSapBERT
                self.encoder = LocalSapBERT(self.bundle / 'encoders/sapbert/090663c3ae57bf35ffe4d0d468a2a88d03051a4d')
                self.encoder._load()
            elif kind == 'e5':
                import onnxruntime as ort
                from transformers import AutoTokenizer
                folder = self.bundle / 'encoders/e5'
                manifest = json.loads((folder / 'encoder_manifest.json').read_text(encoding='utf8'))
                if manifest['query_prefix'] != 'query: ' or manifest['reference_prefix'] != 'query: ':
                    raise ValueError('Incompatible E5 prefix')
                for name, metadata in manifest['files'].items():
                    path = folder / ('model.onnx' if name.endswith('.onnx') else name)
                    if sha256_file(path) != metadata['sha256']:
                        raise ValueError('Corrupt E5 file: ' + name)
                options = ort.SessionOptions()
                options.intra_op_num_threads = 2
                options.inter_op_num_threads = 1
                self.encoder = ort.InferenceSession(str(folder / 'model.onnx'), sess_options=options, providers=['CPUExecutionProvider'])
                self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
            else:
                raise ValueError(kind)
            self.kind = kind
        if kind == 'sapbert':
            return self.encoder.encode(texts, batch_size=8)
        arrays = []
        accepted = {i.name for i in self.encoder.get_inputs()}
        for at in range(0, len(texts), 8):
            batch = self.tokenizer(['query: ' + t for t in texts[at:at+8]], padding=True, truncation=True, max_length=64, return_tensors='np')
            feed = {k: v.astype('int64') for k, v in batch.items() if k in accepted}
            if 'token_type_ids' in accepted and 'token_type_ids' not in feed:
                feed['token_type_ids'] = np.zeros_like(feed['input_ids'])
            hidden = self.encoder.run(None, feed)[0]
            mask = batch['attention_mask'][..., None].astype('float32')
            x = (hidden * mask).sum(1) / mask.sum(1).clip(1)
            arrays.append(x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12))
        result = np.concatenate(arrays).astype('float32')
        if not np.isfinite(result).all():
            raise ValueError('Nonfinite embeddings')
        return result
