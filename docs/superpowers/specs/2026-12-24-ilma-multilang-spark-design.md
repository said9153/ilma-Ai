# Ilma Spark: বহু-ভাষার (Bangla, Banglish, Hindi) fine-tune — design

## কেন
ব্যবহারকারী Ilma-র সাথে বেশিরভাগ কথা বলেন Banglish-এ (বাংলা কথা, ইংরেজি অক্ষরে)। এখনকার `bangla` ধাপ
SFT ডেটার ৫% শুধু বাংলা লিপিতে লেখায়; Banglish বা অন্য ভাষার কোনো উদাহরণ নেই, তাই মডেল Banglish-এ দুর্বল।
লক্ষ্য: "সব ভাষায় মানুষের মতো উত্তর, কোড অপরিবর্তিত"।

## লক্ষ্য
- একই ধাপে (stage-এর নাম `bangla` থাকে, যাতে run_all, notebook, sft ভাঙে না) কয়েকটা ভাষায় লেখানো:
  `bangla.languages: {bn: 0.08, banglish: 0.08, hi: 0.03}` (প্রতিটা SFT প্রার্থীর ভাগ)।
- প্রতিটা উদাহরণ একটাই ভাষায় (ভাষাগুলোর মধ্যে উদাহরণ আলাদা, একই উদাহরণ দুবার না)।
- প্রতিটা ভাষার আলাদা যাচাই, কোড হুবহু থাকার নিয়ম সবার জন্য:
  - bn: বাংলা লিপি ≥ `min_bangla_ratio`
  - hi: দেবনাগরী লিপি ≥ `min_bangla_ratio`
  - banglish: লেখায় বাংলা/দেবনাগরী লিপি নেই (< 5%), আর পরিচিত Banglish শব্দ (ami, kore, ache, hobe, theke…) অন্তত ২টা ও শব্দের ≥ 15%
- id: `#bn` (আগের মতো), `#bl`, `#hi`; source: `+bangla`, `+banglish`, `+hindi`। সব এক ফাইলে `bangla/bangla.jsonl`।
- Kaggle: `kaggle.yaml`-এ languages চালু; notebook ৪ ভাগে: 1 data→bangla, 2 sft, 3 problems→dpo, 4 eval→export।
- system prompt-এ "same language and script" নিয়ম।

## যা না
- নতুন eval set (Banglish/Hindi) — পরে। gate এখন শুধু বাংলা লিপির set দিয়েই।
- Colab, laptop, spark config বদল নয় (languages ফাঁকা = আগের মতো শুধু bn, `share` দিয়ে, হুবহু একই নির্বাচন)।

## Approaches
1. **একই ধাপে বহু ভাষা (বেছে নেওয়া)** — কম কোড, resume/chunk/review সব আগের মতো কাজ করে।
2. প্রতি ভাষায় আলাদা ধাপ — notebook, run_all, STAGES সব বদলাতে হত; লাভ নেই।
3. শুধু system prompt — মডেল শেখে না, Banglish দুর্বলই থাকে।

## Builder-এর হাতে
Banglish শব্দ-তালিকা, prompt-এর ঠিক ভাষা, review.md-তে ভাষার লেবেল।
