# Member 8 → Member 6: critical review & proposed improvements (part 6 only)

> This folder starts from Member 6's **untouched** `member6_final_package_v4.zip` and adds only part-6
> improvements for discussion. **No evaluation code, metrics, or scoring scripts were added.**
> Everything that can change the published v4 numbers is **OFF by default** (`retry_on_reject: false`,
> `min_per_weak_gain: 0.0`), so Member 6's existing logs stay reproducible.

## 1. قراءة نقدية لكود زميلك (ما الذي يحتاج تعديلاً في رأيي)

| # | الملاحظة | الدليل في نسخة زميلك | أثرها |
|---|---|---|---|
| 1 | **فحص الوحدات يرفض كلاماً سليماً** | `verify.py` يطابق كلمة `second` كوحدة زمن حتى في "Check your **second** step" | رفض تلميح صحيح → `review_required` بلا داعٍ (اكتُشف فعلياً أثناء اختبار التعديلات) |
| 2 | **تسريب القيمة المصححة غير مكتشف** | `errors.md` بند 1 و10: "24 and 18" و"160 + 320" تمر لأن الأرقام موجودة في الحوار | التلميح يعطي الإجابة دون أن ينبه النظام؛ يحتاج فحصاً سياقياً ناعماً لا منعاً قاطعاً |
| 3 | **قاعدة القبول تعتمد على مجموع المكاسب فقط** | `errors.md` بند 8: 13 من 42 رداً مقبولاً فيه بُعد ضعيف لم يتحسن، و5 فيها تراجع | `max_weak_drop=0` عالج التراجع، لكن لم يمنع "تجاهل" بُعد ضعيف |
| 4 | **لا توجد محاولة ثانية عند رفض كل المرشّحين** | `errors.md` بند 37: "Adaptive candidate generation ... not needed at 4.7 s" | 42% review flag؛ جزء منها ناتج عن أخطاء قابلة للإصلاح في الصياغة (أرقام/وحدات/طول) |
| 5 | **أمثلة few-shot قد تتكرر** | `src/prompts.py:pick_examples` يختار عشوائياً دون منع تكرار نفس الحوار أو نفس سؤال الطالب | إدخال مثالين لنفس المسألة في برومبت واحد يضعف التنويع |
| 6 | **عقد `/improve` غير ثابت في الـ early returns** | `generate.py`: مسارات `ratings_missing` و`all_dimensions_yes` لا تحتوي `scores_before` / `checks_done` / `attempts` | الـ GUI أو Member 8 يضطر لتفرّع خاص لكل مسار |
| 7 | **تشغيل طويل بلا استئناف** | `generate.py --out` يفتح الملف بـ `"w"` في كل تشغيل | أي انقطاع على Kaggle يضيع كل التوليد السابق |
| 8 | **مجلد الإخراج لا يُنشأ قبل تحميل الـ proxy** | `generate.py main()` يستدعي `get_evaluator` قبل `mkdir` | فشل عند أول تشغيل بمسار جديد غير موجود مع `--evaluator proxy` |

## 2. ما أضفته / عدّلته فعلياً (مع المنطق والمخاطرة)

| الملف | التعديل | ليه / الأثر المتوقع | افتراضياً | مخاطرة للمناقشة |
|---|---|---|---|---|
| `code/verify.py` | استثناء "second/third step" من فحص الوحدات؛ `_NUM_PAIR` / `operand_pairs` لإعطاء علم ناعم `restates_corrected_values` عندما تُجمع أرقام الحوار بصيغة لم تظهر فيه | يصلح خطأً حقيقياً (رفض تلميح سليم) ويلتقط جزءاً من تسريب القيمة المصححة دون أن يمنعه قاطعاً (يرجّح مرشّحاً أنظف فقط) | **مفعّل** (إصلاح bug) | قد يعلّم تلميحاً مشروعاً يجمع رقمين لأول مرة → يخصم 0.5 فقط ولا يرفض |
| `code/src/postprocess.py` | نمط `_LEAK_VALUES` → علم ناعم `answer_value_leak` ("You'll get 42", "it should be 24") | يوسّع كشف تسريب الإجابة بدون رفض قاطع (لأن النص قد يكون مبرراً) | **مفعّل** | يجب أن يقرر الفريق هل يرتقي إلى `HARD_REJECT` أم يبقى ناعماً |
| `code/rank_candidates.py` | وزن الأعلام الجديدة في `SOFT_WEIGHTS`؛ تمرير أعلام `verify()` إلى حساب العقوبة (كانت تُهمَل!)؛ معامل `min_per_weak_gain` اختياري | إصلاح تناقض: كان `verify` يضيف علماً ثم لا يُحسب في الترتيب؛ ومعامل جديد يفرض حداً أدنى لكل بُعد ضعيف | الأعلام **مفعّلة**؛ `min_per_weak_gain=None` (مطابق لـ v4) | تفعيل `min_per_weak_gain=0.1` يقلّص القبول (~36/60 → ~30/60 حسب تحليل `errors.md`) |
| `code/src/prompts.py` | `pick_examples` يفضّل أمثلة من حوارات وأسئلة طالب مختلفة؛ `build_g2_retry` + `retry_instructions` | تنويع الـ few-shot؛ محاولة ثانية موجّهة بأسباب الرفض الفعلية بدل تكرار نفس البرومبت | التنويع **مفعّل**؛ retry **مطفأ** | زمن أطول (~+4.7 ثانية) فقط للحوارات التي فشلت في الجولة الأولى |
| `code/generate.py` | `candidates_retry` + `collect_rejections` + `retry` / `min_per_weak_gain`؛ `--retry`، `--min-per-weak-gain`، `--resume`، `--config`، `--history/--reply/--ratings` (demo)؛ توحيد مفاتيح الإخراج؛ إنشاء مجلد الإخراج مبكراً | كل مسار يُرجع نفس المفاتيح؛ wiki/استئناف؛ تجربة رد واحد مع زميلك بدون GPU بيانات | retry **مطفأ**، الباقي **مفعّل** بلا تغيير على أرقام v4 | `--resume` يعتمد على `id`؛ لا تخلط ملفات injections/subsets مختلفة في نفس `--out` |
| `code/configs/generation_config.json` | `retry_on_reject: false`, `min_per_weak_gain: 0.0` + ملاحظة توضيحية | يوضّح أن التحسينات الجديدة قابلة للتفعيل بسطر واحد دون كسر المرجعية | جاهز للـ A/B | لا شيء |
| `code/README.md` | توثيق الأوامر والاختبارات الجديدة | — | — | — |
| `code/tests/test_member8_improvements.py` | 14 اختباراً بلا GPU لكل التعديلات | يضمن أن v4 لم يتغير وأن المسارات الجديدة تعمل | — | — |

## 3. أسئلة مطروحة على Member 6 للنقاش

1. هل نُبقي `answer_value_leak` و`restates_corrected_values` **عُلمَين ناعمَين** (يخصمان من الدرجة) أم نرفع أحدهما إلى `HARD_REJECT`؟ أعتقد الناعم لأنهما غير حاسمين بدون مراجعة بشرية.
2. هل نفعّل `retry_on_reject: true` في تشغيل الـ A/B القادم؟ التكلفة فقط على الحوارات التي رُفضت أصلاً، والفائدة المرجوة تقليل نسبة `review_required` (42%).
3. هل نجرب `min_per_weak_gain=0.1` كسياسة أشدّ (تُقترح في `errors.md` بند 8) أم نكتفي بـ `max_weak_drop=0`؟ قرار سياسة لا قرار bug.
4. هل نضيف `conversation_id` إلى سجلات التوليد؟ `pick_examples` يستفيد منه إن وُجد، لكنه غير مضمون في كل صفوف البيانات.
5. ما رأيك في إصلاح فحص الوحدات (`second step`) — هل تفضّل قائمة استثناءات أوسع (ordinals +阴凉 "minute mark") أم إعادة صياغة القاعدة من الأساس؟

## 4. أوامر سريعة لعرض التعديلات على Member 6

```bash
cd code
python tests/test_member8_improvements.py     # 14 اختباراً جديداً، بلا GPU
python tests/test_v3.py                       # يؤكد أن قواعد v4 ما زالت كما هي
python generate.py --history "Student: I added 24 and 18 and got 40.\nTutor: Check your addition." \
                   --reply "You'll get 42." \
                   --ratings '{"identification":1,"location":1,"guidance":1,"actionability":1}' \
                   --evaluator none
# تفعيل المحاولة الثانية والقاعدة الأشدّ عند المقارنة:
python generate.py --data-dir DATA --n 60 --retry --min-per-weak-gain 0.1 --out outputs/ab_retry.jsonl --resume
```

`WHO_CHANGED_WHAT.md` في جذر المجلد يسرد كل ملف تغيّر أو أُضيف مقارنةً بالـ zip الأصلي لزميلك.
