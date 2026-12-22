# Training guide: small models trained from scratch

Advice only. Nothing in this guide is applied by code; every choice is yours.
Scope: a tiny decoder-only transformer trained from scratch, one token per character, mapping an input string to an
exact output string. Tags: [P#] a published source (list at the end; most used other tasks or sizes, so treat numbers
as orientation), [R] observed in this system's own earlier runs, [M] a judgement of the guide's author, not tested.

## 1. Order of work when results are bad
- Change the thing most likely to be wrong, one kind of thing at a time, so the next result tells you something. [P1]
- Suspects, cheapest to check first: the labels; the amount and variety of training data; whether training ran long
  enough; the learning rate; the size. [M]
- A model that cannot even fit a handful of its own training examples has a setup problem (learning rate far off,
  far too few steps, wrong labels), not a data problem. [P1]
- Compare two results only if they were scored on the same examples with the same labels. [M]
- An identical recipe on identical data with the same seed gives the same score again: repeating it buys no
  information. [R]
- One training is one draw. The same settings with another random seed have passed once and failed once. [R]

## 2. Every trial scores zero, or near zero
- Zero exact matches is not the same as learning nothing: compare the losses. A loss that fell far with 0 exact means
  learning started and has not finished; a loss that barely moved means it did not start. [M]
- If recipes that differ only in size all score zero, size is probably not the problem. Change something else. [R]
- Things to vary, widely rather than slightly: the learning rate (by 3x to 10x, in both directions), the number of
  training examples (several times more), the number of weight updates (more epochs, smaller batch), longer trials.
  [P2][P3][M]
- Trials that stop on the time limit after few epochs say little: allow more seconds before judging a recipe. [R]
- Tasks that must compute something from the characters (arithmetic, counting, sorting) need far more examples and
  updates than copying or reordering. In one study of small transformers doing digit arithmetic, accuracy jumped only
  somewhere between about 1,000 and 4,000 examples, and random examples with too few hard cases learned poorly. [P4]
- Before concluding a task is unlearnable, check that labels are right and that more data was actually tried. [M]

## 3. How much data, and how varied
- Exact-match learning from scratch often needs thousands of examples, not hundreds. One task here failed every attempt
  with a few hundred examples and passed with a few thousand. [R]
- On small algorithmic tasks, a slightly larger share of the possible inputs can cut the time to generalise by a lot.
  [P3]
- If the validation loss stays well above the training loss and more epochs do not close it, add data. [P2]
- Unused inputs left to label are the cheapest fix when underfitting of the rule (not of the training set) is the
  problem. [M]
- Variety matters as much as count: every field should take many different values, every length and form the user
  uses should appear, and rare cases (long values, carries, boundaries) should not be rare in the data. [P4][P5][M]
- A generator asked the same way repeats itself. Asking with different stated attributes (length, value range, form)
  gives wider data. [P5]

## 4. Checking labels
- The model learns whatever the labels say. A large network can fit even random labels, so a low training loss says
  nothing about whether the labels are right. [P6]
- Label errors are common even in published datasets, and they can reverse which of two models looks better. [P7]
- Labels agreeing with other answers from the same labeller is not proof: a systematic mistake agrees with itself. [R]
- Check against the user's own answers where you can. Judge the labels you are using now, not labels you discarded. [R]
- A labelling method that computes the answer (a program checked on the examples) is usually more consistent than
  writing each answer directly, for tasks a program can express. [R]
- If few labels are right and relabelling does not improve them, the labeller cannot do this task: more data from it
  will not help. [R]

## 5. Learning rate, batch size and weight decay
- For Adam-type optimizers on small transformers, starting points around 0.0003 to 0.001 are common. [P1][P3]
- Too high: the loss jumps or stays flat and high. Too low: the loss falls steadily but slowly and is still falling at
  the last epoch. [P2][M]
- Sweep the learning rate over a wide range first; if the best value is at the edge of what you tried, try beyond it.
  [P2]
- Batch size mainly sets speed and the number of updates per epoch: use what fits well, and re-check the learning rate
  after changing it. A smaller batch gives more updates for the same epochs. [P2]
- Weight decay can help a lot with generalising on small algorithmic data (in one study it more than halved the data
  needed, with values far larger than 0.01). Its best value depends on the learning rate. [P3][P8]

## 6. Epochs, training length and reading loss curves
- Training and validation loss both high and falling at the end: not trained long enough (more epochs or a higher
  learning rate). [P2]
- Lowest validation loss at or near the last epoch: more epochs would likely help. [P2]
- Training loss very low, validation loss high or rising: overfitting; more data or more variety first, then weight
  decay, then a smaller model. [P1][P2]
- A plateau is not the end. Small models on rule-like tasks can sit flat for a long time and then jump, sometimes long
  after the training set is memorised. Do not judge by a flat stretch alone. [P3][R]
- Validation loss can creep up while exact-match accuracy still improves; when you care about exact outputs, look at
  the exact-match score too. [P3][M]
- Training loss rising steadily usually means something is broken or the learning rate is far too high. [P2]
- A schedule that decays the learning rate to zero makes long runs end quietly; a run cut early by time never reaches
  the slow part of the schedule. [M]

## 7. Size
- Start simple and only grow when the small model cannot fit the training data. [P1]
- Cannot fit its own training data after enough updates: too small (or learning rate wrong). Fits the training data
  but not new inputs: size is not the first thing to change; data is. [P1][M]
- A larger model needs more time per update; under a time limit it may get too few updates to beat a smaller one. [M]
- Depth and width both count; heads must divide the width. For moving characters from one place to another, a few
  layers with several heads are usual. [M]

## 8. Data about requests that must be refused
These are the requests used to test (or teach) refusal.
- What belongs here: only a request that has NO correct answer. The rule that turns a valid request into its answer
  cannot be applied to it: something the answer needs is missing, something is the wrong kind of thing, or it asks for
  something else. [P12][R]
- What does not belong: a request worded like the valid ones with the same kinds of values. Another word, name, letter
  or number in a place where the valid requests already differ from each other is still a valid request, also when it
  is unfamiliar, very large, very small or odd: the rule still gives it an answer. A value is out of range only if the
  task itself states a limit. [R]
- Before writing each one, ask what its correct answer would be. If you can work one out, do not write it. [M]
- Make them by breaking a valid request in one way at a time, so it shows exactly what must be noticed. [P9][P10] For
  each place where the valid requests differ: leave that value out and keep the words around it; or put the wrong kind
  of thing there (letters where a number belongs, a number where a word belongs). [P10][M]
- Also: the bare values without the sentence; a request cut off before its end; fixed words removed. [M]
- Then: other operations on the same objects, questions about them, and unrelated requests. [P11][M]
- Write each request exactly as someone would send it. Do not add words that say what is wrong with it. [R]
- Spread the count over these kinds instead of writing many of one kind, and look at which kinds you have none of. [P10]

## 9. Testing refusal and reading the result
- Count by kind. A high total can hide one kind that almost always gets through. [P10][R]
- A test set is only as hard as what is in it: a perfect score on your own set does not mean malformed requests are
  refused. [R]
- A confidence floor alone is a weak refusal test: networks can be very confident on inputs unlike their training
  data. Test it on malformed requests specifically. [P13][P14]
- A check that can see the form of the request and of the answer can refuse what confidence cannot. [M]
- Teaching refusal with examples of refused requests helps most when they are varied and unlike the test ones only in
  detail, not in kind. [P11][P14]
- Measure refusal and correct answers together: refusing everything and answering everything both fail. [P9]
- With 30 to 50 test requests a measured share can easily be 10 points off. Do not pick a setting sitting exactly on a
  required bar. [R][M]

## Sources
- [P1] Karpathy, "A Recipe for Training Neural Networks", 2019. karpathy.github.io/2019/04/25/recipe
- [P2] Godbole et al., "Deep Learning Tuning Playbook", 2023. github.com/google-research/tuning_playbook
- [P3] Power et al., "Grokking", 2022. arXiv 2201.02177
- [P4] Lee et al., "Teaching Arithmetic to Small Transformers", 2023. arXiv 2307.03381
- [P5] Yu et al., "Large Language Model as Attributed Training Data Generator", 2023. arXiv 2306.15895
- [P6] Zhang et al., "Understanding deep learning requires rethinking generalization", 2017. arXiv 1611.03530
- [P7] Northcutt et al., "Pervasive Label Errors in Test Sets", 2021. arXiv 2103.14749
- [P8] Smith, "A disciplined approach to neural network hyper-parameters", 2018. arXiv 1803.09820
- [P9] Gardner et al., "Evaluating Models' Local Decision Boundaries via Contrast Sets", 2020. arXiv 2004.02709
- [P10] Ribeiro et al., "Beyond Accuracy: Behavioral Testing of NLP Models with CheckList", 2020. arXiv 2005.04118
- [P11] Larson et al., "An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction", 2019. arXiv 1909.02027
- [P12] Kaushik et al., "Learning the Difference that Makes a Difference with Counterfactually-Augmented Data", 2019. arXiv 1909.12434
- [P13] Hendrycks and Gimpel, "A Baseline for Detecting Misclassified and Out-of-Distribution Examples", 2016. arXiv 1610.02136
- [P14] Hendrycks et al., "Deep Anomaly Detection with Outlier Exposure", 2018. arXiv 1812.04606
