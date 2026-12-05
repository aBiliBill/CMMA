# Dataset preparation

Obtain the images from the benchmark authors and follow each dataset's terms of use. The repository includes the site split and preparation code. Image files are supplied by the benchmark authors.

## University-1652

Download [University-1652](https://github.com/layumi/University1652-Baseline) and retain the original train and test folders. CMMA uses the drone and satellite views.

```text
DATA/University-1652/
  train/
    drone/<site>/<image>
    satellite/<site>/<image>
  test/
    query_drone/<site>/<image>
    gallery_satellite/<site>/<image>
    query_satellite/<site>/<image>
    gallery_drone/<site>/<image>
```

Pass the two training directories to `train.py` using `--satellite` and `--drone`. Keep the 250 additional sites in the galleries. Standard retrieval uses 37,855 drone queries against 951 satellite candidates and 701 satellite queries against 51,355 drone candidates. The weather experiment selects the 701 query sites at evaluation time.

## SUES-200

Download the 512 × 512 release from the [SUES-200 benchmark](https://github.com/Reza-Zhu/SUES-200-Benchmark). The authors make it available for academic research. After extracting the archive, locate the directory with the following two subdirectories.

```text
SUES-200-512x512/
  satellite-view/<site>/0.png
  drone_view_512/<site>/<height>/0.jpg ... 49.jpg
```

Site IDs run from `0001` to `0200`. Heights are `150`, `200`, `250` and `300` m. [sues_split.json](../sues_split.json) lists the 120 training and 80 test sites used for the released measurements. All four heights use the same split.

Run both commands from the repository root, substituting the path to your extracted data.

```sh
python prepare_sues.py --source /path/to/SUES-200-512x512 --output DATA/SUES-200 --check-only
python prepare_sues.py --source /path/to/SUES-200-512x512 --output DATA/SUES-200 --mode hardlink
```

The first command checks the split, directory layout, filenames and nonempty file sizes without decoding images or creating files. The second creates 57,120 image entries in a new directory. It refuses to overwrite an existing output directory.

The default `hardlink` mode requires both paths on the same filesystem. Linked files share their content with the originals. Treat these files as read-only. Use `--mode copy` for independent files or if hard links are unavailable. If file creation is interrupted, choose a fresh output directory for the next run.

```text
DATA/SUES-200/
  Training/<height>/
    drone/<site>/<image>
    satellite/<site>/0.png
  Testing/<height>/
    query_drone/<site>/<image>
    gallery_satellite/<site>/0.png
    query_satellite/<site>/0.png
    gallery_drone/<site>/<image>
```

For a 150 m training run, use `--satellite DATA/SUES-200/Training/150/satellite --drone DATA/SUES-200/Training/150/drone`. Each height has 6,000 training drone images and 120 satellite images. Train separately for each height.

Both the query and gallery trees contain the same 80 held-out sites at each height. D→S uses 4,000 drone queries and 80 satellite candidates. S→D uses 80 satellite queries and 4,000 drone candidates. Use `--gallery-policy query-locations` for SUES-200, including with distributions that place all 200 sites in the gallery. For University→SUES transfer, pass `--sues-test DATA/SUES-200/Testing`.

See [retrieval evaluation](evaluation.md) for complete commands and [CMMA results](results.md) for the checkpoint used in each experiment.
