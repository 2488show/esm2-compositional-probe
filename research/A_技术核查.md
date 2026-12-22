# A. 技术核查（ESM-2 线性探针组合泛化项目）

核查日期：2026-12-22。所有"结论"均附来源 URL；凡标注"实测"的，是本次在临时环境（transformers 5.27.1 / torch 2.16.0+cpu / scikit-learn 1.10.0，模型 esm2_t6_8M_UR50D）里实际跑出来的结果；凡标注"经验值，非官方"的，没有官方文档支撑，仅供参考。

---

## 1. ESM-2 各尺寸模型卡、1026 的含义、固定版本

### 结论

**（1）仓库已迁移。** `facebook/esm2_*` 这 5 个仓库在 Hugging Face 上现在都 **307 重定向到 `biohub/esm2_*`**（例如 `https://huggingface.co/facebook/esm2_t33_650M_UR50D` → `/biohub/esm2_t33_650M_UR50D`；API 返回的 `id` 也是 `biohub/...`）。`from_pretrained("facebook/esm2_...")` 仍可用（跟随重定向），但手册里应注明规范名已是 `biohub/...`，以免日后旧名失效。

**（2）各尺寸 config.json 实测值**（直接下载 `resolve/main/config.json` 读取）：

| 模型 | hidden_size | num_hidden_layers | num_attention_heads | max_position_embeddings | vocab_size | position_embedding_type | main 分支 commit（2026-12-22） |
|---|---|---|---|---|---|---|---|
| esm2_t6_8M_UR50D | 320 | 6 | 20 | 1026 | 33 | rotary | `c731040fcd8d73dceaa04b0a8e6329b345b0f5df` |
| esm2_t12_35M_UR50D | 480 | 12 | 20 | 1026 | 33 | rotary | `6fbf070e65b0b7291e7bbcd451118c216cff79d8` |
| esm2_t30_150M_UR50D | 640 | 30 | 20 | 1026 | 33 | rotary | `a695f6045e2e32885fa60af20c13cb35398ce30c` |
| esm2_t33_650M_UR50D | 1280 | 33 | 20 | 1026 | 33 | rotary | `08e4846e537177426273712802403f7ba8261b6c` |
| esm2_t36_3B_UR50D | 2560 | 36 | 40 | 1026 | 33 | rotary | `476b639933c8baad5ad09a60ac1a87f987b656fc` |

所有 config 还有 `token_dropout: true`、`pad_token_id: 1`、`mask_token_id: 32`。3B 仓库只有 `pytorch_model-0000x-of-00002.bin` 分片，**没有 safetensors**；其余四个有 `model.safetensors`。

**（3）1026 与 1022 的关系。**
- `max_position_embeddings=1026` 是 HF `EsmConfig` 的默认值，官方描述只是"The maximum sequence length that this model might ever be used with"，**没有**说包不包含 `<cls>/<eos>`。
- 1022 这个数的**出处**是 fair-esm 官方仓库 `scripts/extract.py` 里 `--truncation_seq_length` 的默认值 `default=1022`，即"保留 1022 个残基 + `<cls>` + `<eos>` = 1024 个 token"。
- 1026 = 1024 + 2 的 2 来自 HF 代码的 RoBERTa 式位置编号：`create_position_ids_from_input_ids` 从 `padding_idx+1 = 2` 开始编号，所以 1024 个 token 的最大位置 id 是 1025，位置表需要 1026 行（源码 `modeling_esm.py` 第 1025–1038 行）。**这是从源码推断，不是官方文字说明。**
- **关键事实（实测）：ESM-2 用的是 rotary 位置编码，HF 实现里没有 1026 行的可学习位置表**（`position_embeddings` 仅在 `position_embedding_type=="absolute"` 时创建）。喂 1100 个残基（1102 个 token）前向**不会报错**，输出形状 `[1, 1102, 320]`。也就是说 1026 不是硬上限，而是"训练时裁到 1024 token"的提示；超过 1024 token 的输出质量没有保证。手册里把 1022 当作残基数上限是合理的（与 fair-esm 官方脚本一致），但不要写成"模型最多只能吃 1026 个 token，否则报错"。

**（4）固定版本。** `from_pretrained(..., revision=<commit>)`：transformers 官方说明 `revision` "可以是 branch name、tag name 或 commit id"，默认 `"main"`。commit hash 用 `huggingface_hub.HfApi().model_info(repo).sha` 获得。

### 代码或命令

```bash
# 取当前 main 的 commit hash（会跟随到 biohub）
curl -sL https://huggingface.co/api/models/facebook/esm2_t33_650M_UR50D | python3 -c "import sys,json;d=json.load(sys.stdin);print(d['id'],d['sha'])"
```

```python
from huggingface_hub import HfApi
from transformers import AutoTokenizer, AutoModel

REPO = "biohub/esm2_t33_650M_UR50D"          # 旧名 facebook/... 仍可用，会 307 重定向
REV  = "08e4846e537177426273712802403f7ba8261b6c"   # 2026-12-22 的 main
print(HfApi().model_info(REPO).sha)           # 核对
tok   = AutoTokenizer.from_pretrained(REPO, revision=REV)
model = AutoModel.from_pretrained(REPO, revision=REV).eval()
```

### 来源
- 各 config.json：`https://huggingface.co/facebook/esm2_t{6_8M,12_35M,30_150M,33_650M,36_3B}_UR50D/resolve/main/config.json`（实测下载）
- 模型 API（sha、文件列表、重定向）：`https://huggingface.co/api/models/facebook/esm2_t33_650M_UR50D`（返回 `"id":"biohub/esm2_t33_650M_UR50D"`，HTTP 307 → `/api/models/biohub/...`）
- 模型卡：https://huggingface.co/facebook/esm2_t33_650M_UR50D （卡上只给层数/参数量表，**未提及**任何长度上限；license MIT）
- HF EsmConfig 文档：https://huggingface.co/docs/transformers/model_doc/esm
- HF ESM 源码：https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/esm/modeling_esm.py
- fair-esm 1022 出处：https://raw.githubusercontent.com/facebookresearch/esm/main/scripts/extract.py （`--truncation_seq_length` default=1022）
- `revision` 参数说明：https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/modeling_utils.py （搜 "revision (`str`"）

### 不确定之处
- 模型卡/官方文档**没有**任何一句话说明 1026 是否含特殊符号；上面的 1026 = 1024 + 2（padding_idx 偏移）是读源码推断。
- fair-esm 的 README 当前版本没有写 1024 限制的文字说明，只能从 `extract.py` 默认值反推。
- commit hash 是 2026-12-22 查到的；仓库 lastModified 分别为 2023-03-21（四个小模型）和 2022-12-01（3B），之后未变动，但以后仍需在运行时打印 `model_info().sha` 存档。

---

## 2. transformers 取中间层、池化、非标准氨基酸、截断

### 结论

**（1）hidden_states。** 官方描述："Tuple of `torch.Tensor` (one for the output of the embeddings, if the model has an embedding layer, + one for the output of each layer)"。实测（t6_8M，transformers 5.27.1）：`len(hidden_states) == num_hidden_layers + 1 == 7`；`hidden_states[0]` 与 `model.embeddings(...)` 输出逐元素相等；`hidden_states[-1]` 与 `last_hidden_state` 逐元素相等（含最终 LayerNorm `emb_layer_norm_after`；我原本怀疑 `hidden_states[-1]` 是 LN 之前的值，实测不是）。所以"第 k 层"= `hidden_states[k]`，k=1..L；`hidden_states[0]` 是词嵌入（+token_dropout 缩放）输出，不是任何 Transformer 层。

**（2）平均池化排除 `<cls>/<eos>/<pad>`。** `<cls>` 固定在位置 0，`<eos>` 在 `attention_mask.sum(1)-1`，pad 在 attention_mask==0 处。两种写法实测产生相同 mask：手工置零 或 `tokenizer.get_special_tokens_mask(ids, already_has_special_tokens=True)`（返回 1 的位置就是 cls/eos/pad/unk/mask；注意它也会把 `<unk>` 当特殊符号排除）。

**（3）非标准氨基酸（实测）。** vocab 共 33 个：`<cls> <pad> <eos> <unk> L A G V S E R T I D P K Q N F Y M H W C X B U Z O . - <null_1> <mask>`。**X、B、Z、U、O 都是独立 token**（id 24/25/27/26/28），不会变成 `<unk>`；`.` 和 `-` 也是 token。**大坑：tokenizer 先按空白切分、再用 trie 匹配已知 token；小写字母不在表里，整段 `"mkta"` 会变成一个 `<unk>`（输出 `[<cls>, <unk>, <eos>]`，长度 3）**，不会报错。所以序列必须 `.upper()`，并建议在编码后 `assert len(ids) == len(seq) + 2`。

**（4）截断默认值（实测 + 官方）。** `truncation` 默认 `False`（官方："`False` or `'do_not_truncate'` (default): No truncation"）。更坑的是：ESM tokenizer 的 `tokenizer_config.json` 里 `model_max_length = 1e30`，所以 **`truncation=True` 但不给 `max_length` 时也不会截断**（实测 1500 个 A → 1502 个 token，加 `truncation=True` 仍是 1502）。必须显式 `truncation=True, max_length=1024`（实测得到 1024 个 token，首尾为 cls=0、eos=2，即保留前 1022 个残基）。

### 代码或命令

```python
import torch

@torch.no_grad()
def embed_batch(model, tok, seqs, layers=(6, 12, 33), max_len=1024):
    """返回 {layer: (B, H)} 的残基平均池化向量，排除 <cls>/<eos>/<pad>。"""
    seqs = [s.upper() for s in seqs]                      # 必须大写，否则整条变 <unk>
    enc = tok(seqs, return_tensors="pt", padding=True,
              truncation=True, max_length=max_len)        # 必须显式 max_length
    for s, ids in zip(seqs, enc["input_ids"]):
        n = int((ids != tok.pad_token_id).sum())
        assert n == min(len(s), max_len - 2) + 2, "tokenization 长度异常（小写/非法字符？）"
    enc = {k: v.to(model.device) for k, v in enc.items()}
    out = model(**enc, output_hidden_states=True)
    hs = out.hidden_states                                # len = num_hidden_layers + 1；hs[0] 是嵌入层
    mask = enc["attention_mask"].clone()
    mask[:, 0] = 0                                        # <cls>
    eos = enc["attention_mask"].sum(1) - 1
    mask[torch.arange(mask.size(0)), eos] = 0             # <eos>
    mask = mask.unsqueeze(-1).to(hs[0].dtype)
    denom = mask.sum(1).clamp(min=1)
    return {L: ((hs[L] * mask).sum(1) / denom).float().cpu().numpy() for L in layers}
```

### 来源
- hidden_states 描述、EsmConfig：https://huggingface.co/docs/transformers/model_doc/esm
- `truncation` / `max_length` / `model_max_length` 官方描述：https://huggingface.co/docs/transformers/main_classes/tokenizer
- EsmTokenizer 源码（`_tokenize = text.split()`、未知 token → unk、`build_inputs_with_special_tokens = cls + ids + eos`）：https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/esm/tokenization_esm.py
- vocab.txt / tokenizer_config.json：`https://huggingface.co/facebook/esm2_t33_650M_UR50D/resolve/main/vocab.txt`、`.../tokenizer_config.json`（`"model_max_length": 1000000000000000019884624838656`）
- 实测脚本：本次在 `/tmp/check_esm.py` 运行（transformers 5.27.1）

### 不确定之处
- `hidden_states[-1] == last_hidden_state` 是在 transformers 5.27.1 实测的；旧版本（4.x）行为我未测，手册里应要求运行时 `assert torch.allclose(hs[-1], out.last_hidden_state)` 一次。
- `token_dropout=True` 时嵌入会按 `0.15*0.8` 的固定比例缩放（源码第 239–244 行），推理时无 `<mask>` 不影响相对结果，但会改变绝对数值尺度——探针前做 StandardScaler 即可。

---

## 3. scikit-learn 当前版本与 API 状态

### 结论

**当前稳定版 1.10.0**（PyPI 2026-12-09 发布）。LogisticRegression 在 1.8→1.10 发生了**破坏性变更**，旧手册里的写法会报错或报警：

| 参数 | 1.10.0 状态 | 依据 |
|---|---|---|
| `penalty` | **已移除**（1.8 弃用，1.10 删除）。实测 `LogisticRegression(penalty="l2")` → `TypeError: unexpected keyword argument 'penalty'` | whats_new 1.8 #32659 |
| `C` | **1.10 弃用，1.14 移除**；实测仍可用但发 FutureWarning。替代：`alpha = 1/C` | whats_new 1.10 #32042 |
| `l1_ratio` | 默认 `0.0`（=L2）；`1.0`=L1；`0<x<1`=elastic net；无惩罚用 `alpha=0`（或旧的 `C=np.inf`） | 同上 |
| `solver` | 默认改为 `"auto"`（1.10 新增）：L2/无惩罚 → `lbfgs`；L1/EN → `newton-cd-gram`（n≥p）或 `newton-cd`。实测 `solver_ == "lbfgs"`。`liblinear` 1.10 弃用、1.12 移除；`dual`、`intercept_scaling` 同期弃用 | whats_new 1.10 #35110, #35067 |
| `max_iter` | 默认 100，无变化 | 文档页 |
| `class_weight` | `None` / dict / `"balanced"`，无变化 | 文档页 |

签名（1.10.0 文档页）：
`LogisticRegression(*, alpha=1.0, C='deprecated', l1_ratio=0.0, dual='deprecated', tol=0.0001, fit_intercept=True, intercept_scaling='deprecated', class_weight=None, random_state=None, solver='auto', max_iter=100, verbose=0, warm_start=False)`

**`permutation_test_score`**：签名 `permutation_test_score(estimator, X, y, *, groups=None, cv=None, n_permutations=100, n_jobs=None, random_state=0, verbose=0, scoring=None, params=None)`。官方对 `groups` 的说明："Labels to constrain permutation within groups, i.e. `y` values are permuted among samples with the same group identifier. When not specified, `y` values are permuted among all samples. A warning is raised if each group has a single value of `y`, because permuting within groups then leaves `y` unchanged."——**注意**：这里 `groups` 的语义是"在组内打乱标签"，**不是**"按组切分 CV"。要按簇切分 CV 必须另外把 `cv=StratifiedGroupKFold(...)` 传进去，并通过 `params={"groups": groups}` 让 cv 拿到 groups（1.10 签名里是 `params`，不是旧的 `fit_params`）。如果簇内标签全相同（例如每个簇只有一条序列），组内打乱等于没打乱，p 值会失真——对本项目"按 MMseqs2 簇分组"的情况，**组内打乱不合适**，应改为全局打乱（`groups=None`）并只用 `cv` 做簇感知切分，或自己写置换循环。p 值公式：`(C + 1) / (n_permutations + 1)`，C 为置换得分 ≥ 真实得分的次数。

**`StratifiedGroupKFold(n_splits=5, shuffle=False, random_state=None)`**：官方说明"attempts to return stratified folds with non-overlapping groups"，每个 group 恰好出现在一个测试折；与 `GroupKFold` 的区别是后者让各折组数接近，前者尽量保持类别比例。注意事项："when there is a small number of groups containing a large number of samples the stratification will not be possible and the behavior will be close to GroupKFold"。`GroupKFold` 在 1.10 签名为 `GroupKFold(n_splits=5, *, shuffle=False, random_state=None)`（已支持 shuffle）。

**指标签名**（1.10.0 文档页 + 实测 `inspect.signature`）：
- `roc_auc_score(y_true, y_score, *, average='macro', sample_weight=None, max_fpr=None, multi_class='raise', labels=None)`
- `average_precision_score(y_true, y_score, *, average='macro', pos_label=1, sample_weight=None)`

### 代码或命令

```python
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, permutation_test_score, cross_val_score
from sklearn.metrics import roc_auc_score, average_precision_score

# 1.10 写法：不要再写 penalty=、C=、solver="liblinear"
clf = make_pipeline(
    StandardScaler(),
    LogisticRegression(alpha=1.0, l1_ratio=0.0, max_iter=2000, class_weight="balanced"),
)
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)

# 簇感知 CV（groups 通过 params 传给 cv）
aucs = cross_val_score(clf, X, y, cv=cv, scoring="roc_auc", params={"groups": groups})

# 置换检验：全局打乱标签（不要传 groups=，见上文），cv 仍按簇切
score, perm_scores, pval = permutation_test_score(
    clf, X, y, cv=cv, scoring="roc_auc", n_permutations=200,
    random_state=0, n_jobs=-1, params={"groups": groups},
)

# 固定训练/测试划分时的指标
auc = roc_auc_score(y_test, clf.predict_proba(X_test)[:, 1])
ap  = average_precision_score(y_test, clf.predict_proba(X_test)[:, 1])
```

### 来源
- PyPI 版本：https://pypi.org/pypi/scikit-learn/json （1.10.0, 2026-12-09）
- LogisticRegression 1.10 文档：https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
- 1.10 变更日志（C→alpha #32042、liblinear 弃用 #35067、solver="auto" #35110）：https://scikit-learn.org/stable/whats_new/v1.10.html
- 1.8 变更日志（penalty 弃用并于 1.10 删除 #32659）：https://scikit-learn.org/stable/whats_new/v1.8.html
- permutation_test_score：https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.permutation_test_score.html
- StratifiedGroupKFold：https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html
- GroupKFold / GroupShuffleSplit：https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html 、https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html
- roc_auc_score / average_precision_score：https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html 、https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html

### 不确定之处
- 变更日志说"`alpha=1.0` 与 `C=1.0` 得到相同模型"，但同一段又说 L2 惩罚"gets weaker the larger the training dataset (by a factor of 1/n_samples)"——这描述的是 alpha 的参数化方式，不是目标函数变了；若手册要跨版本复现数值，建议固定 `scikit-learn==1.10.0` 并记录 `alpha`。
- `permutation_test_score` 的 `params` 能否把 `groups` 正确转给 `cv.split`，我没有实测，只依据签名；手册里第一次跑时应检查各折测试集的 group 不与训练集重叠。
- 如果参考项目（第 6 节）在旧版 sklearn 上跑，其 `LogisticRegression(max_iter=2000)` 默认 L2、C=1，在 1.10 等价于 `alpha=1.0, l1_ratio=0.0`。

---

## 4. UniProt REST API

### 结论

**（1）search-fields 中的特征字段（直接读 `https://rest.uniprot.org/configure/uniprotkb/search-fields`，并用 search 接口实测）：**

| 字段 | 存在？ | label | fieldType | 实测 reviewed:true 下命中数（release 2026_04） |
|---|---|---|---|---|
| `ft_transmem` | 是 | Transmembrane | general | 81,016 |
| `ft_transmem_exp` | 是 | Transmembrane | experimental_evidence | 767 |
| `ft_signal` | 是 | Signal Peptide | general | 45,547 |
| `ft_signal_exp` | 是 | Signal Peptide | experimental_evidence | 3,926 |
| `ft_binding` | 是 | Binding site | general | 226,887 |
| `ft_binding_exp` | 是 | Binding site | experimental_evidence | 9,020 |
| `ft_topo_dom` / `_exp` | 是 | Topological domain | general / experimental_evidence | 31,226 |
| `ft_act_site` / `_exp` | 是 | Active site | 同上 | 108,030 |
| `ft_zn_fing` / `_exp` | 是 | Zinc finger | 同上 | 13,297 |
| `ft_disulfid` / `_exp` | 是 | Disulfide bond [FT] | 同上 | 37,776 |
| `ft_intramem` | 是 | — | — | 1,558 |
| **`ft_metal`** | **不存在** | — | — | HTTP 400 `'ft_metal' is not a valid search field` |
| `ft_ca_bind`、`ft_np_bind` | 不存在 | — | — | HTTP 400 |
| `ftlen_transmem`、`ftev_transmem` | 不存在 | — | — | HTTP 400 `'ftlen_transmem' is not a valid search field` |

`_exp` 的含义：配置里 `_exp` 字段的 `fieldType` 是 `experimental_evidence`，无后缀的是 `general`——即 `_exp` 只匹配有实验证据（ECO:0000269 类）的注释。配置文件本身没有一句话解释 `_exp`，这是从 fieldType 推断。**注意数量级差异**：跨膜有实验证据的只有 767 条、信号肽 3,926 条，若手册要求"只用实验证据"，样本量会非常小。

**（2）查询语法（实测命中数，reviewed，release 2026_04）：**
- `(reviewed:true) AND (ft_transmem:*) AND (ft_signal:*)` → 9,254
- `(reviewed:true) AND (ft_transmem:*) AND (ft_signal:*) AND (fragment:false) AND (length:[50 TO 1022])` → 7,834
- `(reviewed:true) AND (ft_transmem:*) AND NOT (ft_signal:*)` → 71,762
- `(reviewed:true) AND NOT (ft_transmem:*) AND NOT (ft_signal:*) AND (fragment:false) AND (length:[50 TO 1022])` → 430,198
- `(reviewed:true) AND (length:[50 TO 1022]) AND (fragment:false)` → 538,507（reviewed 总数 576,073）

**（3）stream 批量下载 TSV + fields**：`GET https://rest.uniprot.org/uniprotkb/stream?query=...&fields=accession,id,length,sequence,ft_transmem,ft_signal&format=tsv[&compressed=true]`。实测返回表头 `Entry	Entry Name	Length	Sequence	Transmembrane	Signal peptide ...`，特征列格式如 `TRANSMEM 30..50; /note="Helical"; /evidence="ECO:0000255"`、`SIGNAL 1..24; /evidence="ECO:0000255"`。无效列名会报 `Invalid fields parameter value 'ft_metal'`。result-fields 配置中确认存在：`accession, id, length, sequence, ft_transmem, ft_signal, ft_binding, ft_topo_dom, ft_act_site, ft_zn_fing, ft_disulfid, organism_id, protein_existence, fragment, reviewed, keyword, xref_pdb`；**没有 `ft_metal`**。

**（4）release 号**：响应头 `X-UniProt-Release: 2026_04`、`X-UniProt-Release-Date: 04-November-2026`、`X-Total-Results: N`（search 和 stream 都返回；`Access-Control-Expose-Headers` 明确列出这几个头）。

**（5）金属结合归属**：UniProt 从 **release 2022_03（2022 年 8 月）** 起废弃了 `METAL`、`CA_BIND`、`NP_BIND` 三种特征键，全部并入 **`BINDING`**（Binding site），并用 `/ligand="Zn(2+)"; /ligand_id="ChEBI:CHEBI:29105"` 限定配体（来源：Annotation of biologically relevant ligands in UniProtKB using ChEBI, Bioinformatics 2023, PMC9825770）。实测：`(reviewed:true) AND (ft_binding:"Zn(2+)")` → 32,118；`ft_binding:"Mg(2+)"` → 38,146；`ft_binding:"Ca(2+)"` → 5,971；`ft_binding:zinc` 只有 24（要用 ChEBI 名称 `Zn(2+)`）。另一条路是关键词 `keyword:KW-0479`（Metal-binding，128,185 条）、`KW-0862`（Zinc，44,034）、`KW-0812`（Transmembrane，82,217）、`KW-0732`（Signal，45,547）。

### 代码或命令

```bash
# 看 release 号与命中数（不下载正文）
curl -sI -G "https://rest.uniprot.org/uniprotkb/search" \
  --data-urlencode "query=(reviewed:true) AND (ft_transmem:*) AND (ft_signal:*) AND (fragment:false) AND (length:[50 TO 1022])" \
  --data-urlencode "fields=accession" --data-urlencode "format=tsv" --data-urlencode "size=1" \
  | grep -i "x-uniprot-release\|x-total-results"

# 批量下载（gzip），注意 stream 要用 --data-urlencode 处理括号/空格
curl -s -G "https://rest.uniprot.org/uniprotkb/stream" \
  --data-urlencode "query=(reviewed:true) AND (fragment:false) AND (length:[50 TO 1022])" \
  --data-urlencode "fields=accession,id,length,sequence,ft_transmem,ft_signal,ft_binding,ft_topo_dom,organism_id,protein_existence,keyword" \
  --data-urlencode "format=tsv" --data-urlencode "compressed=true" \
  -D headers.txt -o swissprot_50_1022.tsv.gz
grep -i x-uniprot-release headers.txt
```

```python
import requests, gzip, io, pandas as pd
r = requests.get("https://rest.uniprot.org/uniprotkb/stream",
                 params={"query": "(reviewed:true) AND (fragment:false) AND (length:[50 TO 1022])",
                         "fields": "accession,length,sequence,ft_transmem,ft_signal,ft_binding",
                         "format": "tsv", "compressed": "true"}, timeout=1800)
r.raise_for_status()
release = r.headers["X-UniProt-Release"]            # 例如 2026_04，写进结果文件名
df = pd.read_csv(io.BytesIO(gzip.decompress(r.content)), sep="\t")
df["has_TM"]  = df["Transmembrane"].notna()
df["has_SP"]  = df["Signal peptide"].notna()
df["has_Zn"]  = df["Binding site"].fillna("").str.contains('/ligand="Zn(2+)"', regex=False)
```

### 来源
- search-fields 配置：https://rest.uniprot.org/configure/uniprotkb/search-fields
- result-fields 配置：https://rest.uniprot.org/configure/uniprotkb/result-fields
- 实测用的接口：`https://rest.uniprot.org/uniprotkb/search`、`https://rest.uniprot.org/uniprotkb/stream`（2026-12-22，release 2026_04）
- 金属结合并入 BINDING（2022_03）：https://pmc.ncbi.nlm.nih.gov/articles/PMC9825770 ；关键词页 https://uniprot.org/keywords/KW-0479
- 响应头清单来自 search 接口的 `Access-Control-Expose-Headers: Link, X-Total-Results, X-UniProt-Release, X-UniProt-Release-Date, X-API-Deployment-Date`

### 不确定之处
- UniProt 网站的帮助页（`www.uniprot.org/help/api_queries`、`/help/binding_site`）是 JS 渲染，抓取只拿到"请开启 JavaScript"占位文本，**未能引用官方帮助页原文**；查询语法以实测为准。
- `_exp` 的确切定义（是只算 ECO:0000269，还是也含 ECO:0000305 等）未查到官方文字说明。
- 命中数会随 release 变化；手册应要求每次运行把 `X-UniProt-Release` 写进文件名。

---

## 5. 去冗余与按簇划分

### 结论

**MMseqs2 `easy-cluster`**
- 命令：`mmseqs easy-cluster input.fasta clusterRes tmp --min-seq-id 0.5 -c 0.8 --cov-mode 1`（README 原例）。
- `--min-seq-id [0,1]`：最小序列一致性，默认 0.0；默认按"等效相似度分数/较长局部比对段长度"估计一致性，`--alignment-mode 3` 时改为严格的"相同残基数/比对列数（含内部 gap）"。
- `-c [0,1]`：最小覆盖率；`--cov-mode 0`（默认）= `alnRes/max(qLen,tLen)` 双向覆盖，`1` = `alnRes/tLen` 只看目标/非中心序列，`2` = `alnRes/qLen` 只看查询/中心序列。
- `--cluster-mode`：0 = greedy set cover（默认），1 = 连通分量，2 = greedy incremental（CD-HIT 式）；`--cov-mode 1,2` 时默认自动改为 greedy incremental（按长度）。
- 输出三个文件（`data/workflow/easycluster.sh` 第 50–52 行）：`clusterRes_cluster.tsv`、`clusterRes_rep_seq.fasta`、`clusterRes_all_seqs.fasta`。
- `*_cluster.tsv` 两列，制表符分隔，无表头：**第一列 = 簇代表序列 ID，第二列 = 簇成员 ID**（官方："The first column always contains the representative sequence, the second contains the cluster member"）；代表自身也占一行；同簇连续成块；ID 取自 FASTA 头第一个空白前的字符串。
- 大数据集可用 `mmseqs easy-linclust`（线性时间，稍不敏感）。

**CD-HIT**
- `-c`：一致性阈值，默认 0.9，定义为"相同氨基酸数 / **较短序列全长**"（`-G 1` 默认全局一致性）。
- `-n`：词长，默认 5，必须随 `-c` 调：`-n 5` 对应 0.7~1.0，`-n 4` 对应 0.6~0.7，`-n 3` 对应 0.5~0.6，`-n 2` 对应 0.4~0.5（更低阈值需 psi-cd-hit）。
- 其他常用：`-M 0`（不限内存，MB）、`-T 0`（全部 CPU）、`-d 0`（.clstr 里保留完整 ID 到第一个空格）、`-aS/-aL`（较短/较长序列的比对覆盖率）。
- 输出 `.clstr` 格式：`>Cluster 0` 块，行如 `0 2799aa, >ID... *`（`*` 为代表），成员行结尾 `at 84%`。

**安装**
- MMseqs2：`conda install -c conda-forge -c bioconda mmseqs2`（bioconda 当前 17.b804f）；也有 `brew install mmseqs2`、静态二进制 `wget https://mmseqs.com/latest/mmseqs-linux-avx2.tar.gz`。**PyPI 上没有 `mmseqs2` 包**（404）；有第三方 `pymmseqs` 1.2.0 封装，非官方。
- CD-HIT：`conda install -c bioconda cd-hit`（bioconda 当前 4.8.1）。**PyPI 上没有 `cd-hit`**（404）。Colab 没有 conda 时，MMseqs2 用静态二进制最省事。

### 代码或命令

```bash
# MMseqs2：30% 一致性、80% 双向覆盖（本项目去同源用）
mmseqs easy-cluster swissprot.fasta clu30 tmp --min-seq-id 0.3 -c 0.8 --cov-mode 0 --threads 8
# 输出 clu30_cluster.tsv：<rep>\t<member>

# CD-HIT（注意 -c 0.5 以下要配 -n 3/2）
cd-hit -i swissprot.fasta -o sp50 -c 0.5 -n 3 -M 0 -T 0 -d 0
```

```python
import pandas as pd, numpy as np
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, StratifiedGroupKFold

clu = pd.read_csv("clu30_cluster.tsv", sep="\t", header=None, names=["rep", "member"])
acc2cluster = dict(zip(clu["member"], clu["rep"]))          # 成员 -> 代表 = 簇 ID
df["cluster"] = df["accession"].map(acc2cluster)
assert df["cluster"].notna().all(), "有序列没进聚类结果（FASTA 头 ID 与 accession 不一致？）"
groups = df["cluster"].values

# 单次 80/20 划分，同簇不跨训练/测试
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
tr, te = next(gss.split(df, df["label"], groups=groups))
assert not set(groups[tr]) & set(groups[te])

# 或 K 折（按类别分层）
for tr, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0).split(df, df["label"], groups):
    assert not set(groups[tr]) & set(groups[te])
```

### 来源
- MMseqs2 README（安装、easy-cluster 示例）：https://github.com/soedinglab/MMseqs2 （raw: https://raw.githubusercontent.com/soedinglab/MMseqs2/master/README.md）
- MMseqs2 用户手册 wiki（Clustering criteria、Cluster TSV format）：https://github.com/soedinglab/MMseqs2/wiki （raw: https://raw.githubusercontent.com/wiki/soedinglab/MMseqs2/Home.md）
- easy-cluster 输出文件名：https://raw.githubusercontent.com/soedinglab/MMseqs2/master/data/workflow/easycluster.sh
- CD-HIT 用户手册：https://github.com/weizhongli/cdhit/blob/master/doc/cdhit-user-guide.wiki （raw: https://raw.githubusercontent.com/weizhongli/cdhit/master/doc/cdhit-user-guide.wiki）
- bioconda 版本：https://api.anaconda.org/package/bioconda/mmseqs2 、https://api.anaconda.org/package/bioconda/cd-hit
- GroupShuffleSplit / GroupKFold / StratifiedGroupKFold：见第 3 节链接

### 不确定之处
- MMseqs2 `--min-seq-id` 的默认一致性估计是回归近似值，与 CD-HIT 的"按较短序列全长"定义不同，两者 30% 不可直接等同；手册应只选一个工具并写死参数。
- 对 UniProt 下载的 FASTA（头形如 `>sp|P12345|NAME_HUMAN ...`），MMseqs2 默认解析 ID 的规则会取 `sp|P12345|NAME_HUMAN` 整段还是 accession，未实测；最稳妥是自己生成 `>P12345` 形式的 FASTA 再聚类。

---

## 6. 参考项目 taodor24/esm2-composition-probe（commit 689635f7）

### 结论

**可访问**（通过 git 匿名 clone 读取；commit `689635f7a6fe5fa6b9af64d012ffb4ab85d756ad`，2026-08-10，"Readme update"）。文件：`README.md, requirements.txt, data.py, embed.py, experiment.py, run.py, results/*.csv, figures/*.png`。

**重要：这个仓库的"composition"指的是氨基酸组成（amino-acid composition），不是本项目的"特征组合泛化"。** 它研究的问题是"ESM-2 在亚细胞定位任务上的信号，有多少只是氨基酸组成 + 家族记忆"。它**没有**"四组划分（A only / B only / A+B / neither）"，也没有跨膜/信号肽标签。下面按实际内容记录，手册引用它时必须改口。

- **任务与标签**：人类 Swiss-Prot 蛋白二分类——正例 = `Cell membrane`/`Plasma membrane`（label 1），负例 = `Nucleus`（label 0）；定位文本同时提到两者的（321 条）与两者皆无的（11,201 条）丢弃（`data.py::_label`）。
- **数据来源**：`https://rest.uniprot.org/uniprotkb/stream`，`QUERY = "organism_id:9606 AND reviewed:true"`，`FIELDS = "accession,sequence,cc_subcellular_location,length,protein_families"`，format tsv。
- **长度规则**：`len_ok = df.sequence.str.len().between(50, 1022)`；只保留 20 种标准氨基酸（`STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")`）；按完全相同序列去重。**50–1022 的"来源"在仓库里只有一行注释：`MAX_LEN = 1024  # 1022 residues + CLS + EOS special tokens`**，下限 50 没有给出理由。
- **数据量**：20,431 → 7,802（nucleus 4,730 / membrane 3,072）。4,393 个家族，中位家族大小 1。
- **模型/层**：`facebook/esm2_t6_8M_UR50D`（最小尺寸），**只用最后一层 `last_hidden_state`**（320 维），残基平均池化，排除 cls/eos/pad（`embed.py::_embed_batch`，用 `get_special_tokens_mask(..., already_has_special_tokens=True)`）；`BATCH_SIZE = 8`；tokenizer 调用 `truncation=True, max_length=MAX_LEN`。缓存：`data/embeddings.npz`，键为 accession（`compute_or_load_embeddings`）。
- **五种表示**：A 组成（20 频率 + log 长度，21 维）；B ESM-2；C ESM-2 残差化（`experiment.py::residualize`，只在训练折拟合 `LinearRegression`）；D 仅 log 长度；E = A+C 拼接。
- **划分方式（两种，各 5 个 seed）**：`train_test_split(test_size=0.2, stratify=y)` 随机分层；`GroupShuffleSplit(n_splits=1, test_size=0.2)` 按 UniProt `protein_families` 字符串分组（无家族者各自成单例组 `"singleton:"+accession`）。
- **分类器**：`StandardScaler` + `LogisticRegression(max_iter=2000)`（其余默认），指标 `roc_auc_score`；每个 (表示, seed) 做 1000 次 bootstrap，用于**配对差值** CI（`paired_diff`）。
- **主要数字**（`results/representations.csv`，5 seed 均值，[min,max]）：随机划分 A 0.901 / B 0.974 / C 0.836 / D 0.548 / E 0.974；家族划分 A 0.884 / B 0.952 / C 0.829 / D 0.511 / E 0.952。配对差：B−A 0.073 [0.059,0.089]（随机）、0.068 [0.049,0.087]（家族）；B−C 0.138/0.123；C−D 0.288/0.318。随机划分下 51.5% 的测试蛋白在训练集有同家族成员；53.3% 的蛋白属于 ≥2 成员的家族。每维 R²（组成→ESM 维度）中位 0.466，40% 维度 >0.5。
- **结论**：组成单独 0.901；去掉线性可由组成预测的部分后 ESM 仍 0.836，远高于长度基线，"ESM-2 carries substantial non-compositional signal"；E 不超过 B 是构造使然（span(A,C)=span(A,B)）。
- **作者自写局限**（README "Limitations"）：家族分组用 UniProt `protein_families` 字符串而非序列一致性，"The stronger test — clustering by sequence identity (e.g. MMseqs2 at 30% identity) and splitting by cluster — was not run"；只用 8M 模型；只有线性探针和线性残差化；单任务单物种；UniProt 注释本身部分是计算预测。
- **可复用的命令/函数名（原样）**：`python run.py`；`data.load_data()`；`embed.compute_or_load_embeddings(df)`、`embed._embed_batch(model, tokenizer, seqs)`；`experiment.composition_features`、`experiment.fit_eval`、`experiment.residualize`、`experiment.paired_diff`、`experiment._split`、`experiment.run_representations`、`experiment.family_leakage_stats`、`experiment.residual_r2`；常量 `SEEDS = [0,1,2,3,4]`、`N_BOOT = 1000`、`MODEL_NAME`、`CACHE_PATH`、`MAX_LEN`。
- **对本项目可直接借用的三段代码**：`_embed_batch` 的排除特殊符号池化；`compute_or_load_embeddings` 的按 accession 键缓存（防止顺序错位）；`residualize` 的"只在训练折拟合"写法。
- **它的 sklearn 写法在 1.10 仍可跑**（`LogisticRegression(max_iter=2000)` 未显式传 penalty/C）。

### 代码或命令

```bash
git clone https://github.com/taodor24/esm2-composition-probe && cd esm2-composition-probe && git checkout 689635f7
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && python run.py
```
本地副本：`/home/claude/taodor24/esm2-composition-probe`（已 checkout 到 689635f7）。

### 来源
- https://github.com/taodor24/esm2-composition-probe （README、`data.py`、`embed.py`、`experiment.py`、`run.py`、`results/representations.csv`、`results/dataset_stats.csv`、`results/family_stats.csv`，commit 689635f7）

### 不确定之处
- 任务描述里预期的"四组划分/训练测试由哪些组构成/正负例是谁"在该仓库里**不存在**；如果原手册把这些归到这个仓库名下，那是张冠李戴（或者指的是另一个同名/不同 commit 的仓库——本次只能访问到这一个，其 git 历史共 9 个 commit，无其他分支内容）。
- 结果表中的 AUC 是作者提交的 CSV，我没有重新运行验证。

---

## 7. Colab 经由 ssh 跑这类任务的常见坑（经验值，非官方，除非另注）

### 结论

**官方可查的部分：**
- Colab FAQ 原文：免费版且无 compute unit 余额时，"remote control such as SSH shells, remote desktops" 属于被禁止的用法，"may be terminated at any time without warning"；购买付费计划并保持正余额可解除。"notebooks can run for at most 12 hours"，空闲会超时，VM 空闲一段时间后被删除。→ **手册必须写明：ssh 方式只能在付费且有余额时用；所有中间产物必须落盘到 Google Drive 或及时下载，不能指望 VM 存活超过一个会话。**
- FAQ 没有列出具体 GPU 型号或显存（"The types of GPUs and TPUs that are available in Colab vary over time"）。

**经验值，非官方：**
- **权重显存**：fp32 ≈ 参数量×4 B，fp16/bf16 ≈ ×2 B。8M ≈ 0.03 GB；35M ≈ 0.14 GB；150M ≈ 0.6 GB；650M ≈ 2.6 GB（fp32）/1.3 GB（fp16）；3B ≈ 12 GB（fp32）/6 GB（fp16）。3B 在 16 GB 卡上只能用 fp16 且 batch 很小。
- **激活显存**：推理（`torch.no_grad()`）下主要是注意力矩阵 `B × heads × L² × 2–4 B` 和各层隐状态；L=1024 时 650M 单条序列约几百 MB。建议起始 batch：8M/35M → 32–64；150M → 16–32；650M → 8（fp32）/16（fp16）；3B → 1–2（fp16）。**按长度排序后再分 batch**（短的一起、长的一起）可把显存峰值和 padding 浪费都压下来；最长的那一批先跑，OOM 立刻暴露。
- **OOM 处理**：`torch.cuda.OutOfMemoryError` 时把该批 batch 减半重试；别在同一进程里反复 OOM 后继续（碎片化），捕获后 `torch.cuda.empty_cache()`。`output_hidden_states=True` 会同时保留全部 L+1 层，650M×34 层×1024×1280×4 B ≈ 180 MB/序列——只取需要的几层后立刻 `.cpu()`。
- **缓存格式**：mean-pooled 向量是稠密矩阵 N×H（Swiss-Prot 全量约 54 万 × 1280 × 4 B ≈ 2.8 GB，8M 模型 ≈ 0.7 GB），用 **`.npy`（单矩阵）+ 同名 accession 列表文本**最简单稳妥，`np.load(mmap_mode="r")` 可内存映射；多层/多模型用 `.npz`（但 `np.savez` 不能追加、必须整体重写——参考项目正是这样做的）；需要**追加写、按行随机读、分块压缩**时用 `.h5`（h5py 3.16.0，`create_dataset(..., maxshape=(None,H), chunks=True)`）。千万不要把 float32 存成 pickle 的 Python 列表。统一存 float32 或 float16（探针前要 StandardScaler，float16 够用但要注意极值）。
- **后台运行与日志**：ssh 掉线会杀掉前台进程。用 `nohup python embed.py > embed.log 2>&1 &` 或 `tmux new -s emb` 再在里面跑（`tmux attach -t emb` 回来看）。日志里每 N 批打印"已完成/总数 + 当前显存 `torch.cuda.max_memory_allocated()/2**30`"。脚本要**可断点续跑**：按 accession 键检查缓存，只算缺失的（参考项目 `compute_or_load_embeddings` 的做法），每 K 批就 flush 一次到磁盘。
- **其它**：`pip install` 后记录 `pip freeze > env.txt`；HF 下载的权重默认在 `~/.cache/huggingface`，VM 重建会丢，650M/3B 建议设 `HF_HOME` 到 Drive；匿名下载 HF 有配额提示（本次实测看到 "Your IP address has downloaded a large amount without being logged in"），设 `HF_TOKEN` 登录可避免被限流。

### 代码或命令

```bash
# 后台跑 + 日志
tmux new -d -s emb "cd /content/proj && python embed.py --model biohub/esm2_t33_650M_UR50D --layers 6,12,33 > logs/embed.log 2>&1"
tail -f logs/embed.log
# 或
nohup python embed.py > logs/embed.log 2>&1 &
```

```python
# 断点续跑 + 按长度排 batch + OOM 减半（骨架）
import numpy as np, torch, h5py
def run(df, model, tok, layers, out_h5, batch=16):
    with h5py.File(out_h5, "a") as f:
        done = set(f["accession"][:].astype(str)) if "accession" in f else set()
        todo = df[~df.accession.isin(done)].sort_values("length", ascending=False)
        i = 0
        while i < len(todo):
            chunk = todo.iloc[i:i+batch]
            try:
                vecs = embed_batch(model, tok, chunk.sequence.tolist(), layers)   # 见第 2 节
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); batch = max(1, batch // 2); print("OOM -> batch", batch); continue
            append(f, chunk.accession.values, vecs)                              # 自己实现：maxshape=(None,H) 的 resize+写入
            i += len(chunk)
```

### 来源
- Colab FAQ（SSH 限制、12 小时、VM 回收）：https://research.google.com/colaboratory/faq.html
- h5py 版本：https://pypi.org/pypi/h5py/json
- 其余均为经验值，非官方。

### 不确定之处
- 显存数字和 batch 建议是估算，没有在 Colab 实测；手册应要求首次运行时打印 `torch.cuda.max_memory_allocated()` 并据此调整。
- 用户的 `ssh colab` 具体是什么方案（Colab Pro + 自建隧道，还是其它服务），我无法核实其是否受上面 FAQ 条款约束。

---

## 手册里应改写的句子

1. **模型名**：`facebook/esm2_*` → 注明"现为 `biohub/esm2_*`，旧名 307 重定向"；并把本次查到的 5 个 commit hash 写进手册，运行时用 `revision=` 固定。
2. **"1026 = 1024 残基 + 2 个特殊符号" 类说法**：改为"HF config 的 `max_position_embeddings=1026`，官方文档未解释其含义；项目采用 fair-esm 官方 `extract.py` 的默认 `--truncation_seq_length 1022`，即最多 1022 个残基 + `<cls>` + `<eos>` = 1024 个 token；ESM-2 为 rotary 位置编码，超长序列不会报错但未保证质量"。
3. **"tokenizer 会自动截断到模型最大长度"**：错。必须写 `truncation=True, max_length=1024`；`truncation=True` 单独无效（`model_max_length=1e30`），默认 `truncation=False`。
4. **"X/B/Z/U/O 会被映射为 `<unk>`"**：错。它们各是独立 token；真正会变 `<unk>` 的是小写字母或其它字符，且**整条序列**会坍缩成一个 `<unk>`。手册要加 `.upper()` 和长度断言。
5. **"hidden_states 第 0 个是第一层输出"**：改为"第 0 个是嵌入层输出，第 k 个是第 k 层输出，共 L+1 个；`hidden_states[-1]` 等于 `last_hidden_state`（transformers 5.27.1 实测）"。
6. **LogisticRegression 的 `penalty="l2", C=1.0, solver="lbfgs"`**：`penalty` 在 1.10 已删除会 TypeError；`C` 已弃用；改为 `LogisticRegression(alpha=1.0, l1_ratio=0.0, max_iter=2000)`（`solver` 留默认 `"auto"` 即 lbfgs）；`liblinear` 不要用。固定 `scikit-learn==1.10.0`。
7. **`permutation_test_score(..., groups=cluster)` 表示"按簇做置换检验"**：错。`groups` 是"组内打乱标签"，簇内常常只有一个样本或一种标签，会退化并触发警告；按簇切分应通过 `cv=StratifiedGroupKFold` + `params={"groups": ...}`，置换保持全局。
8. **任何提到 `ft_metal` 的地方**：该字段不存在（HTTP 400）。金属结合自 2022_03 起并入 `ft_binding`，筛选用 `ft_binding:"Zn(2+)"`（ChEBI 名）或关键词 `keyword:KW-0479`/`KW-0862`。`ft_ca_bind`、`ft_np_bind`、`ftlen_*`、`ftev_*` 同样不存在。
9. **"只用实验证据的特征"**：如需如此，用 `ft_transmem_exp`/`ft_signal_exp`，但要写明样本量只有 767 / 3,926（reviewed，2026_04），与全量 81,016 / 45,547 相差两个数量级，A+B 同时有实验证据的交集会更小。
10. **参考项目描述**：原手册如写"taodor24/esm2-composition-probe 做了四组划分、正例 A+B……"必须删改。该仓库是"氨基酸组成 vs ESM-2 信号"的亚细胞定位实验（nucleus vs membrane，8M 模型，最后一层，`protein_families` 分组），作者自己指出没做 MMseqs2 30% 簇划分——这正是本项目要补的，可以作为动机引用。
11. **"50–1022 的长度规则来自参考项目/论文"**：参考项目只在注释里写 `1022 residues + CLS + EOS`，50 的下限没有依据；手册应自己给理由（例如短肽标注稀疏）或改为可调参数。
12. **MMseqs2 安装写 `pip install mmseqs2`**：PyPI 无此包；改为 `conda install -c conda-forge -c bioconda mmseqs2` 或静态二进制。CD-HIT 同理（`conda install -c bioconda cd-hit`），`-c 0.5` 以下必须配 `-n 3`/`-n 2`。
13. **`*_cluster.tsv` 列含义**：第一列是代表序列，第二列是成员（含代表自身一行）；以此构造 `member→rep` 映射作为 group。
14. **Colab 部分**：加一句官方条款——免费/无余额时 ssh 被明文禁止并可能随时被杀；运行上限 12 小时；一切缓存写 Drive 并支持断点续跑。
15. **UniProt 版本记录**：每次下载把响应头 `X-UniProt-Release`（当前 2026_04）写进文件名与结果表。
