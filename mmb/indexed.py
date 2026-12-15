"""Fairseq datasets with the existing audio_ccas collation and normalization."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
from fairseq.data.audio.raw_audio_dataset import RawAudioDataset

from animal2vec.nn.audio_tasks import FileAudioLabelDataset
from .window_reader import read_ssl_window


class IdentityBatch:
    def set_identities(self, names):
        # 60 bits leave room for the original mask clone offsets.
        ids = np.asarray([int(s[:15], 16) for s in names], dtype=np.int64)
        if len(ids) != len(self.sizes) or len(np.unique(ids)) != len(ids):
            raise ValueError("ambiguous window identities")
        self.identities = ids

    def collater(self, samples):
        data = super().collater(samples)
        if data:
            data["net_input"]["window_id"] = torch.from_numpy(self.identities[data["id"].numpy()])
        return data


class IdentifiedWavDataset(IdentityBatch, FileAudioLabelDataset):
    def __init__(self, manifest_path, **kwargs):
        super().__init__(manifest_path=manifest_path, **kwargs)
        # fairseq equalizes mask counts within each minibatch. Preserve neighbours
        # so the verification mask for a window is stable across epochs.
        self.shuffle = Path(manifest_path).stem == "pretrain"
        self.set_identities(Path(manifest_path).with_suffix(".ids").read_text(encoding="utf-8").splitlines())


class IndexedAudioDataset(IdentityBatch, FileAudioLabelDataset):
    def __init__(self, manifest_path, rate, sample_rate, max_sample_size, min_sample_size,
                 normalize, pad, num_buckets, conv_feature_layers, return_labels=False, **kwargs):
        if (rate not in (8000, 16000, 32000) or sample_rate != 32000
                or min_sample_size != 80000 or max_sample_size != 80000 or return_labels):
            raise ValueError("unexpected indexed SSL contract")
        RawAudioDataset.__init__(
            self, sample_rate=sample_rate, max_sample_size=max_sample_size,
            min_sample_size=min_sample_size, shuffle=Path(manifest_path).stem == 'pretrain', pad=pad,
            normalize=normalize, feature_encoder_spec=conv_feature_layers,
        )
        self.rate = rate
        self.return_labels = False
        self.path = Path(manifest_path)
        self._stream = None
        self._pid = None
        offsets, ids = [], []
        role = {"pretrain": "train", "valid_0": "validation"}[self.path.stem]
        with self.path.open("rb") as stream:
            offset = 0
            for line in stream:
                row = json.loads(line)
                if row["split"] != role or row["n_samples_32k"] != 80000 or row["eligible_max_hz"] != 32000:
                    raise ValueError("split, support or clock mismatch")
                if not Path(row["master_path"]).is_absolute():
                    raise ValueError("absolute master paths required")
                offsets.append(offset)
                ids.append(row["window_id"])
                offset += len(line)
        if not ids:
            raise ValueError("empty indexed split")
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self.sizes = np.full(len(ids), 80000, dtype=np.int64)
        self.skipped_indices = set()
        self.set_identities(ids)
        self.remap = None
        if self.shuffle and os.environ.get('MMB_TRAIN_SAMPLE'):
            from .v4.sampler import mapping
            self.remap = mapping(self.identities)
        self.set_bucket_info(num_buckets)

    def __len__(self):
        return len(self.sizes)

    def __getstate__(self):
        return dict(self.__dict__, _stream=None, _pid=None)

    def __getitem__(self, index):
        if self._stream is None or self._pid != os.getpid():
            if self._stream is not None:
                self._stream.close()
            self._stream = self.path.open("rb")
            self._pid = os.getpid()
        actual = int(self.remap[index]) if self.remap is not None else index
        self._stream.seek(int(self.offsets[actual]))
        row = json.loads(self._stream.readline())
        if int(row["window_id"][:15], 16) != self.identities[actual]:
            raise ValueError("changed window index")
        samples = read_ssl_window(row, self.rate)
        return {"id": index, "source": self.postprocess(torch.from_numpy(samples), 32000)}
