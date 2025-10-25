from functools import partial
from math import exp
import math
import re

import ast
import datasets
from packaging import version

from lm_eval.api.instance import Instance
from lm_eval.api.task import ConfigurableTask

import os
def _aut_squad_metric(predictions, references):
    import evaluate

    squad_metric = evaluate.load("squad_v2")
    return squad_metric.compute(predictions=predictions, references=references)
def _aut_squad_agg(key, items):
    predictions, references = zip(*items)
    return _aut_squad_metric(predictions, references).get(key, 0)


class AUTSquadv(ConfigurableTask):
    VERSION = 1
    DATASET_PATH = "Data-AUT-QA-ReadingComprehention-Text-500-clean.csv"
    # DATASET_PATH = os.path.join(os.getcwd(), "lm_eval", "tasks", "aut_squad", "Data-AUT-QA-ReadingComprehention-Text-500-clean.csv")

    DATASET_NAME = None

    def download(self, *args, **kwargs):
        from datasets import load_dataset
        # ds = load_dataset("csv", data_files={"train": self.DATASET_PATH})
        from datasets import load_dataset

        # اگر TSV نیست، delimiter="," و quotechar='"' کمک می‌کند
        ds = load_dataset(
            "csv",
            data_files={"train": self.DATASET_PATH},
            delimiter=",",
            quotechar='"',
            encoding="utf-8",
        )
        needed_columns = ['title', 'context', 'question', 'answers', 'index', 'answers_annot']
        ds = ds.map(lambda x: {k: x[k] for k in needed_columns if k in x})


        # فقط ردیف‌هایی که واقعاً داده دارند را نگه دار
        def _is_valid(ex):
            def _ok(x):
                return x is not None and str(x).strip() != ""
            return _ok(ex.get("title")) and _ok(ex.get("context")) and _ok(ex.get("question"))

        ds = ds.filter(_is_valid)

        


        def format_squad(example):
            # همیشه خروجی بده
            answers_text = []
            answer_starts = []

            raw_answers = example.get("answers")
            raw_annots  = example.get("answers_annot")

            if raw_answers is not None and str(raw_answers).strip() != "":
                try:
                    parsed = ast.literal_eval(raw_answers)
                    if isinstance(parsed, list):
                        answers_text = [str(x) for x in parsed]
                    else:
                        answers_text = [str(parsed)]
                except Exception:
                    answers_text = [str(raw_answers)]
            if raw_annots is not None and str(raw_annots).strip() != "":
                try:
                    annots = ast.literal_eval(raw_annots)
                    if isinstance(annots, (list, tuple)):
                        for a in annots:
                            if isinstance(a, (list, tuple)) and len(a) >= 2:
                                answer_starts.append(int(a[1]))
                except Exception:
                    pass

            if not answer_starts:
                    answer_starts = []


            return {
                "id": str(example.get("index", "")),
                "title": example.get("title", "") or "",
                "context": example.get("context", "") or "",
                "question": example.get("question", "") or "",
                "answers": {
                    "text": answers_text,               # لیست
                    "answer_start": answer_starts,      # لیست
                },
            }

        self.dataset = ds.map(format_squad)
        ex = self.dataset["train"][0]
        assert isinstance(ex["answers"], dict) and "text" in ex["answers"], type(ex["answers"])

                   

    def __init__(self, config=None):
        super().__init__(config={"metadata": {"version": self.VERSION}})

    def has_training_docs(self):
        return True

    def has_validation_docs(self):
        return True

    def has_test_docs(self):
        return False

    def training_docs(self):
        return self.dataset["train"]

    def validation_docs(self):
        return self.dataset["train"]
    
    def doc_to_text(self, doc):
        return (
            "Title: "
            + doc["title"]
            + "\n\n"
            + "Background: "
            + doc["context"]
            + "\n\n"
            + "Question: "
            + doc["question"]
            + "\n\n"
            + "Answer: "
        )
    def should_decontaminate(self):
        return True

    def doc_to_decontamination_query(self, doc):
        return doc["context"]

    def doc_to_target(self, doc):
        ans = doc.get("answers", {})
        # اگر به هر دلیلی answers هنوز رشته بود، تبدیلش کن
        if not isinstance(ans, dict):
            try:
                parsed = ast.literal_eval(ans)
                if isinstance(parsed, dict):
                    ans = parsed
                elif isinstance(parsed, list):
                    ans = {"text": [str(x) for x in parsed], "answer_start": [0]*len(parsed)}
                else:
                    ans = {"text": [str(parsed)], "answer_start": [0]}
            except Exception:
                ans = {"text": [str(ans)], "answer_start": [0]}

        answer_list = ans.get("text", [])
        answer = answer_list[0] if len(answer_list) > 0 else "unanswerable"
        return " " + str(answer)

    

    def construct_requests(self, doc, ctx, chat_template=None, apply_chat_template=False, **kwargs):
        """
        دو نوع ریکوئست می‌سازیم:
        1) generate_until برای تولید پاسخ
        2) چند loglikelihood برای سنجش احتمالِ بی‌پاسخی با پروب‌های مختلف
        """
        probes = [
            " " + "unanswerable",
            " " + "نامشخص است",
            " " + "بی‌پاسخ است",
            " " + "پاسخی وجود ندارد",
            " " + "اطلاعات لازم در متن نیست",
        ]

        reqs = []

        # 1) تولید پاسخ تا اولین خط جدید (و با سقف توکن اختیاری)
        gen_kwargs = {"until": ["\n", "\n\n"]}  # max_gen_toks اختیاریه
        reqs.append(
            Instance(
                request_type="generate_until",
                doc=doc,
                arguments=(ctx, gen_kwargs),
                idx=0,
                **kwargs,
            )
        )

        # 2) برای هر پروب یک loglikelihood جداگانه
        for i, p in enumerate(probes, start=1):
            reqs.append(
                Instance(
                    request_type="loglikelihood",
                    doc=doc,
                    arguments=(ctx, p),
                    idx=i,  # حواست باشه: از 1 شروع کردیم چون 0 برای generate_until بود
                    **kwargs,
                )
            )

        return reqs
    def _norm_fa(self, s: str) -> str:
        if not s: return ""
        s = s.strip()
        s = re.sub(r"\s+", " ", s)
        s = s.replace("ي", "ی").replace("ك", "ک").replace("\u200c", "")
        s = re.sub(r"ـ+", "", s)
        s = s.strip(" .،؛؟!…,:;")
        return s

    def process_results(self, doc, results):
        import math

        # 0) متن تولیدی
        continuation = results[0]
        pred_text = self._norm_fa(continuation or "")

        # 1) همه‌ی لاگ‌لایکلیهودهای پروب‌های No-Answer
        #    results[1:] مثل [(logp, is_greedy), (logp, is_greedy), ...]
        ll_pairs = results[1:]
        logprobs = [lp[0] for lp in ll_pairs] if ll_pairs else []

        # اگر هیچ پروبی نبود (خیلی بعید)، یک مقدار خیلی کوچک بگذار
        if not logprobs:
            no_answer_logprob = float("-inf")
        else:
            # ساده و موثر: بیشینه‌ی logprob بین همه‌ی پروب‌ها
            no_answer_logprob = max(logprobs)

           
        no_answer_probability = math.exp(no_answer_logprob)

        # تمیزکاری خروجی تولیدی برای EM بهتر
        # pred_text = (continuation or "").strip()
        # pred_text = pred_text.strip(" .،؛؟!…")

        predictions = {
            "id": doc["id"],
            "prediction_text": pred_text,
            "no_answer_probability": no_answer_probability,
        }
        references = {"id": doc["id"], "answers": doc["answers"]}

        return {
            "exact": (predictions, references),
            "f1": (predictions, references),
            "HasAns_exact": (predictions, references),
            "HasAns_f1": (predictions, references),
            "NoAns_exact": (predictions, references),
            "NoAns_f1": (predictions, references),
            "best_exact": (predictions, references),
            "best_f1": (predictions, references),
        }

    

    def aggregation(self):
        """
        :returns: {str: [float] -> float}
            A dictionary where keys are the names of submetrics and values are
            functions that aggregate a list of metrics
        """
        return {
            "exact": partial(
                _aut_squad_agg, "exact"
            ),  # Exact match (the normalized answer exactly match the gold answer)
            "f1": partial(
                _aut_squad_agg, "f1"
            ),  # The F-score of predicted tokens versus the gold answer
            "HasAns_exact": partial(
                _aut_squad_agg, "HasAns_exact"
            ),  # Exact match (the normalized answer exactly match the gold answer)
            "HasAns_f1": partial(
                _aut_squad_agg, "HasAns_f1"
            ),  # The F-score of predicted tokens versus the gold answer
            "NoAns_exact": partial(
                _aut_squad_agg, "NoAns_exact"
            ),  # Exact match (the normalized answer exactly match the gold answer)
            "NoAns_f1": partial(
                _aut_squad_agg, "NoAns_f1"
            ),  # The F-score of predicted tokens versus the gold answer
            "best_exact": partial(
                _aut_squad_agg, "best_exact"
            ),  # Best exact match (with varying threshold)
            "best_f1": partial(
                _aut_squad_agg, "best_f1"
            ),  # Best F1 (with varying threshold)
        }

    def higher_is_better(self):
        """
        :returns: {str: bool}
            A dictionary where keys are the names of submetrics and values are
            whether a higher value of the submetric is better
        """
        return {
            "exact": True,  # Exact match (the normalized answer exactly match the gold answer)
            "f1": True,  # The F-score of predicted tokens versus the gold answer
            "HasAns_exact": True,  # Exact match (the normalized answer exactly match the gold answer)
            "HasAns_f1": True,  # The F-score of predicted tokens versus the gold answer
            "NoAns_exact": True,  # Exact match (the normalized answer exactly match the gold answer)
            "NoAns_f1": True,  # The F-score of predicted tokens versus the gold answer
            "best_exact": True,  # Best exact match (with varying threshold)
            "best_f1": True,  # Best F1 (with varying threshold)
        }


