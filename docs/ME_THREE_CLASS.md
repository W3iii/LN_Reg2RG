# ME Lesion Encoder 三分類實驗

使用 Matching V3.2 的 ME train 和 val。三個實驗共用 ViTQ、隨機初始化、seed 0、40 epochs、batch size 64、學習率 0.0003。預設 vitq 不把直徑當視覺輸入。三個 query 仍依序是 Size、Type、RADS。Type 的索引依序是 0 Subsolid、1 Solid、2 Calcified。RADS 保留四級。

| 實驗 | 逐顆 Type 監督 | MIL Loss |
|---|---|---|
| E1 | Strong 279 | 關閉 |
| E2 | Strong 279、Weak 188、FormerPartial 11 | 關閉 |
| E3 | 同 E2 | 第 11 epoch 起加入 247 組、738 顆 |

三組使用相同的病灶清單和完整群組取樣。4,087 顆可參與 RADS，4,078 顆有 M1 參與 log 尺寸 Smooth L1。Type 只對有該實驗標籤的樣本計算。類別權重固定用 Strong train 數量的平方根倒數，再將加權平均正規化為 1。逐顆 CE 分子乘上 Strong 1、Weak 0.5、FormerPartial 0.5，分母只加總類別權重，因此整批都是 Weak 時仍會降權。E3 的 Noisy-OR 按群組與類別計算，每個目標類別各需至少一顆符合。預設總損失為 Size + RADS + Type，E3 暖身後另加 0.5 × MIL。

三組主要 Type 評估只使用相同 57 顆 Strong val，三類各 49、6、2 顆，少數類別指標容易波動。選模延用 Size Spearman + RADS quadratic kappa + Strong macro-F1。E3 若最佳 epoch 在暖身期，該 checkpoint 尚未受到 MIL 監督。metrics.json 另存 expanded_ 指標，涵蓋全部 102 顆逐顆候選。混淆矩陣列為標籤，欄為預測。bag_hit 為群組目標命中比例。以上標籤均為自動配對候選。

## 唯讀檢查

在專案根目錄設定 DATA_ROOT 指向 reg2rg_nifti_ME_LDCT，ME_TYPE_CSV 預設指向同層的 matching_v3/v32_3class/ME/nodules.csv。可用 PY 指定 Python 執行檔。

```bash
bash scripts/train_lesion_encoder.sh --me3 --check
```

檢查模式只讀 CSV，不建立 crop cache、模型或訓練輸出。省略 --check 時，--me3 仍預設檢查。舊腳本無參數時保留既有四分類訓練行為。

## 正式實驗入口

只有明確指定 --me3 --train 才會從新入口啟動訓練。ARMS 預設為 E1 E2 E3，可指定單組。WEAK_WEIGHT、FORMER_WEIGHT、W_MIL、MIL_WARMUP 分別控制弱標籤、原 Partial、MIL 權重及暖身長度。各組輸出至 outputs/me3_<arch>_<arm>_seed<seed>/，重用同名設定會覆寫該實驗結果。預測時 predict_types_v2.py 依 checkpoint 的 type_names 選擇三或四分類。三分類不能直接還原成 GGO 與 Part-solid 的細分類。
