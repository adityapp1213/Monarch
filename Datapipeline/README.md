# Monarch data pipeline

This directory contains the working Colab notebook used to convert raw datasets into frozen Omni-Embed vectors. The notebook is an execution artifact; the root numbered Markdown documents are the architecture specification.

## Fixed pipeline contract

```text
download one raw dataset to Colab local disk
-> inspect and validate its schema
-> encode with nvidia/omni-embed-nemotron-3b
-> normalize and cast to float16
-> save resumable .npy shards and aligned metadata to Google Drive
-> validate shape, dtype, finite values, norms, row counts, and _SUCCESS
-> delete only the local raw-data cache
-> continue with the next dataset
```

Drive layout:

```text
MyDrive/Monarch/embeddings/<domain>/<dataset_name>/
  embeddings_00001.npy
  embeddings_00002.npy
  metadata.jsonl
  manifest.json
  _SUCCESS
```

Each embedding row is a normalized `2048`-d `float16` native encoder vector. Projection to Monarch's internal `1536`-d space happens during adapter training, not during extraction.

The active low-cost extraction profile uses a Tesla T4 with a hard process cap of `13.7 GB`. Dataset batch size may be reduced when long or multimodal records approach that cap.

Training, validation, benchmark, and test splits must remain explicitly separated. Evaluation-only datasets such as the available AI2D test release are not added to the training corpus.
