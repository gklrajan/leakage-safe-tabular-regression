# Competition data

Place the files downloaded from the Kaggle **House Prices: Advanced Regression
Techniques** competition here:

- `train.csv`
- `test.csv`
- `sample_submission.csv`
- `data_description.txt`

After accepting the competition rules, the Kaggle CLI can download the archive:

```bash
kaggle competitions download \
  -c house-prices-advanced-regression-techniques \
  -p data
unzip data/house-prices-advanced-regression-techniques.zip -d data
```

The competition page identifies the dataset license as MIT. Downloaded files
are nevertheless ignored because a source repository should contain the code
and provenance—not unnecessary copies of its input data. The training command
validates the CSV schema before it starts.

Source: [Kaggle House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data)
