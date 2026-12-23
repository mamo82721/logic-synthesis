# 基於等價節點拼接之邏輯電路最佳化

把多次 `&deepsyn` 的合成結果，利用等價節點拼接成 AND 節點更少的電路。

展示網頁：https://mamo82721.github.io/logic-synthesis/

## 環境

- Linux、macOS 或 Windows WSL
- Python 3.10 以上
- 編譯 ABC 需要 `git`、`make`、`gcc`／`g++`

## 安裝

```bash
# 1. 編譯 ABC
git clone https://github.com/berkeley-abc/abc
cd abc
git checkout 521895a
make ABC_USE_NO_READLINE=1 abc
export ABC=$PWD/abc
cd ..

# 2. 下載本專案
git clone https://github.com/mamo82721/logic-synthesis
cd logic-synthesis
pip install -r requirements.txt
```

重新開終端機後，要再設定一次 `ABC` 的路徑。

## 執行

對一個電路執行完整方法：

```bash
python main.py circuits/mcnc_misex3.aig --seconds 8
```

畫面會顯示每個階段的 AND 節點數與 CEC 驗證結果，最後的電路存成 `result.aig`。

| 參數 | 說明 | 預設 |
|---|---|---|
| `--seconds` | 每次 `&deepsyn` 的秒數 | 3 |
| `--seed` | 隨機種子起始值 | 50 |
| `--jobs` | 同時執行幾個 `&deepsyn` | 2 |
| `--out` | 輸出檔名 | `result.aig` |

## 重現實驗

```bash
# 由 results/ 的資料算出改善率、勝平負、信賴區間與檢定（幾秒）
python experiments/summary.py

# 重跑主要實驗；後面加電路名稱就只跑那幾個
python experiments/compare.py new.csv mcnc_duke2 mcnc_root
python experiments/compare.py new.csv

# 重跑補充實驗（單次長時間合成）
python experiments/long_run.py long.csv
```

`&deepsyn` 以秒數為限，結果會隨電腦速度略有不同。

## 檔案

| 位置 | 內容 |
|---|---|
| `main.py` | 兩階段合成與拼接 |
| `splice/simulate.py` | 等價節點搜尋 |
| `splice/splice.py` | 局部結構拼接、成本評估、循環檢查 |
| `splice/verify.py` | CEC 驗證與反例回饋 |
| `splice/abc_tool.py`、`splice/aig.py` | 呼叫 ABC、讀寫 AIG 檔 |
| `experiments/` | 主要實驗、補充實驗、統計 |
| `circuits/` | 113 個測試電路與每個電路的時間預算 |
| `results/` | 實驗結果 |
| `docs/` | 展示網頁 |

## 來源

- 邏輯合成與等價驗證：[Berkeley ABC](https://github.com/berkeley-abc/abc)
- 測試電路 ISCAS'85、ISCAS'89、MCNC：[ispras/hdl-benchmarks](https://github.com/ispras/hdl-benchmarks)
