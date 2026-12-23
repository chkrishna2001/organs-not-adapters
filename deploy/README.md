# The demo on your own Modal account

A chat page where a large frozen model (the *core*) takes a task from you and:

1. checks whether it can do the task itself;
2. if not, whether an organ it already built can;
3. if neither, judges how hard the task is and proposes an organ: its size, the training rows and where they come from, its
   estimate of the time, and what it needs from you (for example more examples);
4. waits for your yes or no;
5. on yes, writes its own scripts in a sandbox, trains the organ from scratch and submits it to a gate. It chooses how long
   to train. There is no time limit; **Stop** on the page ends a build.

**Status: this app has not been deployed or run.** An earlier form of it (the same two containers, Llama 3.3 70B, without
steps 1 to 4) was run on Modal. Steps 1 to 4 have only been run with a scripted stand-in core. This is a development demo,
not part of the paper and not evidence.

## Deploy

Once: `pip install modal pyyaml`, then `modal setup` to sign in to your account. From the repository's root, with a code of
your own (at least 8 characters):

```bash
ORGANISM_ACCESS_CODE=choose-your-own-long-code modal deploy deploy/modal_app.py
```

PowerShell:

```powershell
$env:ORGANISM_ACCESS_CODE="choose-your-own-long-code"; modal deploy deploy/modal_app.py
```

The first deploy downloads the weights on CPU and checks their hashes, which takes a while. Modal prints two addresses. Open
the one ending in `page` as `<address>/#code=<your code>`. The first load wakes both containers; the core takes several
minutes. The other address is the core's server: it needs a key that is made at each deploy and that you never handle.

Anyone with the page's address and your code can spend your Modal credit. To change the code, deploy again.

## Settings

Set these before `modal deploy`, in the same way as the code.

| Variable | Default | Meaning |
|---|---|---|
| `ORGANISM_CORE_MODEL` | `llama-3.3-70b-awq` | a name below, or a Hugging Face repository (then also give the two next ones) |
| `ORGANISM_CORE_REVISION` | | the repository's commit, for your own repository |
| `ORGANISM_CORE_GPU` | from the table | the core's GPU |
| `ORGANISM_TRAIN_GPU` | `T4` | the GPU that trains organs; a bigger one trains bigger organs faster |

| Name | Weights | GPU | License | Run with this demo? |
|---|---|---|---|---|
| `llama-3.3-70b-awq` | about 40 GB | A100-80GB | Llama 3.3 Community License (an ungated 4-bit copy by a third party) | yes, in the earlier form |
| `qwen3-coder-30b` | about 61 GB | A100-80GB | Apache-2.0 | **no** |
| `qwen2.5-coder-32b-awq` | about 19 GB | A100-40GB | Apache-2.0 | **no** |
| `qwen3-coder-next-fp8` | about 80 GB | H200 | Apache-2.0 | **no** |

Read the model's license before you use it.

## Cost

Modal's list prices on 2026-12-23, per hour while a container is up; check <https://modal.com/pricing>.

| Part | Per hour |
|---|---|
| Core on A100-40GB / A100-80GB / H200 | $2.19 / $2.69 / $4.99 |
| Page and training on T4, with its CPU and memory | about $0.76 |

With the default settings both together are about $3.45 an hour. The core's container stops 5 minutes after its last
request, so a long training costs less than that, and it then takes a few minutes to wake again. A 3-hour build is roughly
$3 to $11. Modal's free monthly credit was $30 on that date.

## Stop

```bash
modal app stop organism-demo
```

That ends billing for the containers. Organs live only in the page's memory and are lost when its container stops, which also
happens 15 minutes after you close the tab, so keep the tab open during a build. Modal ends any container after 24 hours.
The downloaded weights stay in a volume, which Modal may charge for: `modal volume delete organism-weights`.
