# Research proposal and compute request

**Proposed paper title** — *Batched semidefinite programs for certified quantum bounds on Bell inequalities*

**Research question** — For which batch sizes and NPA levels does GPU batching deliver more verified Bell bounds per second than solving the same problems individually, at the same absolute accuracy? A crossover point, including a region where the CPU wins, would be a publishable benchmark finding to investigate.

## Proposal text for the Google Cloud form

Bell inequalities bound correlations between distant measurements. The Navascués–Pironio–Acín (NPA) hierarchy bounds their quantum values using semidefinite programming. In a survey of inequalities, thousands of programs can share exactly the same constraints. We will test whether batching these programs on a GPU reduces the time to obtain independently verifiable bounds.

Our open-source JAX prototype already reproduces the CHSH quantum value on CPU. In a seeded pilot, all 64 two-setting objectives reached a certified interval width below 0.0001. We seek Compute Engine GPU and CPU instances to determine the batch sizes at which this approach pays off.

In weeks 1–2, we will reproduce the pilot on one GPU and extend the moment-matrix builder to CGLMP with three outcomes and I3322. In weeks 3–4, we will validate the larger relaxations and compare identical instances against SCS and academic MOSEK where available. In weeks 5–6, we will vary batch size, repeat each measurement at least five times, and report median throughput, spread, accuracy, and compilation overhead. Cloud Storage will hold run records and certificates. We will publish the code, seeds, verification procedure, and benchmark tables. The same cloud configuration will let other groups reproduce the comparison and extend it to new inequalities.

## Proposed budget inputs

These are six-week planning allowances. Replace them with measured runtimes after the first GPU pilot. The dollar request is the chosen region's calculator total. The Google form asks for both the total and its shareable estimate link. [Application form](https://edu.google.com/programs/credits/research/) · [Pricing calculator](https://cloud.google.com/products/calculator)

| Resource | Planned quantity | Work |
| --- | ---: | --- |
| Compute Engine VM with one NVIDIA L4 | 24 VM-hours | 4 h for calibration, 12 h for larger levels and batch sweeps, 8 h for repeats and reruns |
| Eight-vCPU comparison VM | 24 VM-hours | 8 h per inequality family for sequential references, CPU scaling and repeat runs |
| VM boot disks | Two 30 GiB disks for their provisioning periods | OS, dependencies and solver workspace |
| Regional object storage | 5 GiB for two months | Seeds, certificates, raw timings and tables |

Select the VM and storage in the same supported region and enter the actual disk retention period. Check both regional model quota and global GPU quota. For an AWS submission, describe the same bounded benchmark and price the corresponding EC2, EBS and S3 resources. [Google GPU quota](https://docs.cloud.google.com/compute/resource-usage#gpu_quota) · [AWS calculator](https://calculator.aws/)

## Where to run and who can apply

| Route | What it provides | Who can use it |
| --- | --- | --- |
| Google Colab | Free interactive GPU sessions with variable hardware, runtime and availability | Use the project notebook for a first pilot. [Colab FAQ](https://research.google.com/colaboratory/faq.html) |
| Kaggle Notebooks | Free GPU notebook access subject to account quota and capacity. Kaggle lists T4 ×2 following its P100 retirement. | Import the notebook, enable Internet for the package install, and choose a GPU accelerator. This pilot uses one device. [Kaggle accelerator announcement](https://www.kaggle.com/discussions/product-announcements/735239) · [Kaggle notebooks](https://www.kaggle.com/docs/notebooks) |
| Google Cloud Research Credits | Up to US$1,000 for PhD students and US$5,000 for eligible faculty or postdocs | Egypt is on the country list. Verify institutional eligibility. The application asks for a project proposal of up to 250 words, a cost estimate and billing account ID. [Eligibility](https://support.google.com/google-cloud-higher-ed/answer/10324705?hl=en) · [Guidelines](https://support.google.com/google-cloud-higher-ed/answer/10724468?hl=en) · [Apply](https://edu.google.com/programs/credits/research/) |
| AWS Cloud Credit for Research | Eligible student requests up to US$5,000. Cloud benchmark pilots are an explicit program category. | Graduate, postgraduate and PhD students at accredited research institutions, plus eligible full-time research staff and faculty. Use the applicant's institutional email and AWS account. [Program and application](https://aws.amazon.com/government-education/research-and-technical-computing/cloud-credit-for-research/) · [FAQ](https://aws.amazon.com/government-education/research-and-technical-computing/cloud-credit-for-research/faqs/) |

An undergraduate can run the free notebook now. For an institutional application, an eligible supervisor leading the research can apply in their own capacity. Keep personal, institutional and billing details in the provider form.

## Papers to cite

1. Navascués, Pironio & Acín (2008), *A convergent hierarchy of semidefinite programs characterizing the set of quantum correlations*. This establishes the hierarchy and explains why its relaxations give upper bounds. [Paper](https://arxiv.org/abs/0803.4290)
2. Cleve, Høyer, Toner & Watrous (2004), *Consequences and limits of nonlocal strategies*. The vector description of two-party XOR games motivates the small CHSH pilot and its attainable lower bound. [Paper](https://arxiv.org/abs/quant-ph/0404076)
3. O’Donoghue, Chu, Parikh & Boyd (2016), *Conic optimization via operator splitting and homogeneous self-dual embedding*. Cite this for the SCS reference method in the benchmark. [Paper](https://web.stanford.edu/~boyd/papers/scs.html)
