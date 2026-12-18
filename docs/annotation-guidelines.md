# TE-GCN annotation guidelines

[中文版](#中文版)

## Sentiment annotation

### Protocol reported in the manuscript

In Section 5.2, the validation set consists of 200 Chinese texts (119 positive and 81 negative) and 200 English texts (73 positive, 65 neutral and 62 negative). The unit of annotation is one text. Two annotators read the texts independently and use only the content. User identities, community labels and model predictions are hidden during annotation. Chinese has two sentiment classes, positive and negative. English also has a neutral class.

Table 5(a) reports Cohen's κ for agreement between annotators and Macro-F1 for BERT sentiment classification. The study uses Spearman correlation to compare community-pair polarisation derived from the adjudicated human labels with the values computed using BERT. It also compares two sets of annotated text pairs using a two-sided Mann-Whitney U test. The sets are different-topic pairs with the same sentiment and same-topic pairs with opposite sentiments. For each text pair, the test uses the absolute difference in BERT valence scores. Under Section 4.2, the valence score is the positive class probability minus the negative class probability.

### Decision rules for repeat annotation

Show each annotator the same item ID, language and text. Retain negation, punctuation and emojis that help convey tone. Base the label on the sentiment the writer expresses in the supplied text. Give one label to the whole item when the wording supports a clear choice. The examples below were written for this guide.

#### Choose a sentiment label

- Use **positive** for approval, gratitude, relief or another favourable feeling. "I'm relieved everyone is safe" is positive because the writer expresses relief.
- Use **negative** for disapproval, anger, sadness, fear or another unfavourable feeling. "I'm disappointed by the way this was handled" is negative because the writer explicitly expresses disappointment.
- Use **neutral** for an English text with a clear meaning that expresses neither positive nor negative sentiment. "Police said two people were injured" is neutral because the writer reports what happened in factual terms. A factual statement such as "The briefing starts at three" also qualifies as neutral in English.
- Flag a **Chinese text** for review when it gives too little evidence to choose positive or negative. A factual sentence such as "发布会下午三点开始。" ("The briefing starts at three.") is an example. Use the review status until a positive or negative label can be justified.

#### Handle difficult texts

- Read **negation** together with the words it modifies. "I'm not at all satisfied with this response" expresses dissatisfaction. Label it negative.
- Follow the writer's intended meaning when **irony** is clear from the text. "Great, another pointless delay" conveys frustration through "another pointless delay". Label it negative.
- Identify who expresses the sentiment in a **quotation**. "A passenger called the delay 'disgraceful'" reports the passenger's opinion. Label it neutral in English if the writer gives no evaluation of their own. "I agree that the delay was disgraceful" expresses the writer's disapproval and is negative.
- Where **both polarities** are present, use the sentiment that the writer clearly emphasises in the overall judgement. "The staff were helpful, but I'm deeply disappointed with the outcome" is negative because the conclusion stresses disappointment. Flag the item if neither polarity is clearly dominant.
- Flag **incomplete or ambiguous texts** when their sentiment depends on missing context. For a post consisting of a link alone, record that the supplied text gives no basis for a label. Treat emojis and punctuation as cues when their meaning is clear within the item.

### Review and records for repeat annotation

1. Each annotator records an initial label independently and notes the words or expression that support it. If the item needs review, leave the initial label blank and record the reason. Preserve both initial decisions for the agreement calculation.
2. Use the shared label when both annotators agree on a class. Review disagreements and flagged items after both annotators have finished. Compare the textual cues and check the label definitions. Enter a final label when the review resolves the item, and record the reason. Leave the final label blank if the item remains unresolved.
3. For example, if one annotator reads "Great, another pointless delay" as positive and the other reads it as negative, the review can assign negative because the full sentence expresses frustration. Preserve both initial labels and enter negative as the final label.
4. In a repeat annotation round, calculate Cohen's κ separately for each language using items with two initial class labels. Report how many items entered that calculation. Match the final human labels to BERT predictions by item ID for Macro-F1. Report any unresolved items excluded from classifier evaluation.

Each record contains `text_id`, `language` (`zh` or `en`), `annotator_1_label`, `annotator_2_label`, `annotator_1_note`, `annotator_2_note`, `final_label`, `review_status` and `review_note`. Use `positive` or `negative` for either language and `neutral` for English. After review, use `agreed` for an initial agreement, `adjudicated` for an item resolved in review and `unresolved` for an item with a blank final label.

Reproducing Table 5(a) requires the original text list, labels, BERT outputs and pair assignments. The community comparison also requires the correspondence between texts and communities and the rules used to aggregate human labels.

## 中文版

### 人工情感标注

#### 论文中报告的做法

论文第 5.2 节使用 200 条中文文本（正向 119 条、负向 81 条）和 200 条英文文本（正向 73 条、中性 65 条、负向 62 条）进行验证。以单条文本为标注单位。两位标注者独立阅读并仅依据文本内容判断，标注时看不到用户身份、社区标签或模型预测。中文使用正向和负向两类，英文另设中性。

表 5(a) 用 Cohen's κ 衡量两位标注者的一致性，用 Macro-F1 衡量 BERT 情感分类的效果。研究用复核后的人工标签计算社区对的极化值，再与 BERT 算出的极化值做 Spearman 相关比较。第 5.2 节还对两组已标注的文本对做双侧 Mann-Whitney U 检验。两组分别是不同话题且情感相同的文本对，以及同一话题且情感相反的文本对。检验用的是每个文本对中两条文本的 BERT 情感分数之差的绝对值。按照第 4.2 节，BERT 的情感分数等于正向类别的概率减去负向类别的概率。

#### 复标时的判定规则

给两位标注者提供相同的文本编号、语言和文本。保留能帮助判断语气的否定词、标点和表情符号。根据当前文本判断发帖者表达的情感。能明确判断时，每条文本给一个整体标签。以下例句均为本指南编写的示例。

##### 选择情感标签

- **正向**用于表达认可、感谢、欣慰等积极情感的文本。例如“知道大家都平安，我放心了。”其中“放心了”表达了欣慰，标为正向。
- **负向**用于表达批评、愤怒、失望、悲伤、恐惧等消极情感的文本。例如“这种做法太让人失望了。”其中“失望”表达了发帖者的评价，标为负向。
- **中性**用于含义清楚、未表达正向或负向情感的英文文本。例如“Police said two people were injured.”（警方称有两人受伤。）这是对事件经过的事实陈述，标为中性。“The briefing starts at three.”（发布会下午三点开始。）也标为中性。
- **中文文本**只有正向和负向两种标签。例如“发布会下午三点开始。”只陈述时间，无法据此选择正向或负向，先标记待复核。

##### 容易产生分歧的情况

- 遇到**否定词**，连同它修饰的词语一起理解。“我对这个答复一点也不满意”表达不满，标为负向。
- 遇到**反讽**，根据完整句子判断。“太好了，又白等了一上午。”中的“白等”表明说话者在抱怨，标为负向。
- 遇到**引语或转述**，先判断是谁在表达情感。“A passenger called the delay 'disgraceful'.”（一位乘客称这次延误太不像话了。）发帖者只转述乘客的评价，英文文本标为中性。“I agree that the delay was disgraceful.”（我也觉得这次延误太不像话了。）发帖者表达了自己的不满，标为负向。
- 一条文本**同时有正负情感**时，依据发帖者明确强调的整体评价判断。“工作人员很热心，可我对最后的结果非常失望。”后半句强调对结果的失望，标为负向。两种情感同样明显时，标记待复核。
- **文本残缺或语意不明**时，记录缺少的线索。例如某条帖子只有网址，标记待复核并说明仅凭提供的文本无法判断。表情符号和标点在含义明确时可作为语气线索。

#### 复标时的复核与记录

1. 两位标注者各自填写初判标签，并记下支持判断的字词或表达。需要复核时，初判标签留空，并记录原因。两份初判都保留，用来计算一致性。
2. 两人给出同一类别时，将该类别作为最终标签。两人完成独立标注后，再复核分歧项和待复核项。回看文本线索和标签定义，能定类时填写最终标签并记录理由。复核后仍无法定类的条目，最终标签留空。
3. 例如，对“太好了，又白等了一上午”，一人因“太好了”初判为正向，另一人因“白等”初判为负向。复核时结合整句，确认发帖者在表达不满，可把最终标签定为负向。两份初判和复核理由一并保留。
4. 复标时，按语言用两人均给出初判类别的条目计算 Cohen's κ，并报告纳入数量。按文本编号将人工最终标签与 BERT 的预测类别配对，计算 Macro-F1。另行记录因未能定类而未纳入分类评估的条目。

每条记录包含文本编号、语言（`zh` 或 `en`）、两人的初判标签和理由、最终标签、复核状态及复核理由。两种语言均使用 `positive` 或 `negative`，英文还可使用 `neutral`。复核完成后，初判一致记为 `agreed`，经复核确定标签记为 `adjudicated`，仍无法定类记为 `unresolved`。

复算表 5(a) 需要原始文本清单、标签、BERT 输出和配对记录。社区层面的比较还需要文本与社区的对应关系，以及人工标签的汇总规则。
