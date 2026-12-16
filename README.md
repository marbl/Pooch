# POOCH

Parent-of-Origin Classification of Haplotypes.

POOCH is a Snakemake-based pipeline for assigning chromosome labels and determining the parent of origin (maternal or paternal) of near-complete genome assemblies.

```bash
 / \__          ┌─────────────────────────────────────┐
(    @\___      │               POOCH                 │
 /         O    │ Parent Of Origin Classification     │
/   (_____/     │          Of Haplotypes              │
/_____/   U     └─────────────────────────────────────┘

```

The input contigs do not need to be telomere-to-telomere assemblies and may consist of multiple scaffolds, but they must be correctly assigned to their respective haplotypes.
<img src="figures/inputContigs.png" alt="input Contigs" width="1000">

## Paper data

* Pooch paper : [Kim, Juhyun, et al. "Parent-of-origin classification for diploid genomes using Pooch." bioRxiv (2026): 2026-11.](https://www.biorxiv.org/content/10.64898/2026.11.23.767630v1)
* The scripts and data used in this study are available in a separate GitHub repository: [link](https://github.com/jjuhyunkim/Pooch_paper).
* The GRCh38 coordinates of the iDMRs and differential methylation levels at individual CpG sites are available on the UCSC Genome Browser: [link](https://genome-test.gi.ucsc.edu/s/juhyunkim/Imprinting_on_GRCh38).

## Installation

### Run with Apptainer/Singularity

Pooch can be run from an Apptainer/Singularity image. Download `pooch_v${VERSION}.sif` from [aws repository](https://s3-us-west-2.amazonaws.com/human-pangenomics/index.html?prefix=publications/Pooch_2026/container/). Bind the directory that contains your inputs and where outputs should be written, set it as the working directory inside the container, and call the bundled workflow wrapper:

```bash
apptainer exec \
	--bind "$PWD:/work" \
	--pwd /work \
	pooch.sif \
	/opt/Pooch/pooch-workflow/pooch-prediction --help
```

`singularity exec` can be used with the same arguments:

```bash
singularity exec \
	--bind "$PWD:/work" \
	--pwd /work \
	pooch.sif \
	/opt/Pooch/pooch-workflow/pooch-prediction --help
```

When input files live outside the current directory, bind those directories too and pass the paths as they appear inside the container. For example, this run binds the current directory as `/work` and a directory of precomputed chains as `/chains`:

```bash
sample=HG00741
chain_dir=/path/to/chains

apptainer exec \
	--bind "$PWD:/work" \
	--bind "$chain_dir:/chains" \
	--pwd /work \
	pooch.sif \
	/opt/Pooch/pooch-workflow/pooch-prediction \
		--bam "/work/${sample}.bam" \
		--chain_hap1 "/chains/${sample}.hap1_to_chm13.chain" \
		--chain_hap2 "/chains/${sample}.hap2_to_chm13.chain" \
		--platform ONT \
		--personalized_genome "/work/${sample}.assembly.refOriented.fasta.gz" \
		--hap1_name mat \
		--hap2_name pat \
		-o "$sample" \
		-d "$sample"
```

### Local installation !! Recommended !!

```bash
# Download the latest version of Pooch from Release tab
wget https://github.com/marbl/Pooch/archive/refs/tags/v${version}.tar.gz
tar -zxvf v${version}.tar.gz
cd Pooch-${version}

# create the environment from the provided yml file
mamba env create -n pooch -f environment.yml

# activate the environment
mamba activate pooch

# move into pofo_tools within Pooch
cd pofo_tools/

# install the python package
pip install .

# move into the workflow directory
cd ../pooch-workflow

# check the prediction wrapper
./pooch-prediction --help
```

## Prediction

### What It Does

- Aligns ONT or HiFi reads to a personalized diploid genome
- Calls methylation from primary alignments
- Lifts methylation calls back to the model reference coordinates, CHM13 by default
- Builds chain-based chromosome assignments
- Predicts parent-of-origin labels per chromosome

For female samples, chromosome X prediction uses the difference in XIST promoter methylation proportions between Hap1 and Hap2 (`XIST_diff = Hap1 - Hap2`). If the proportion is missing for either haplotype, the workflow uses 0 for that haplotype and continues chromosome X prediction. If both proportions are missing, `XIST_diff` is 0.

### Pipeline at a Glance

```bash
job                                   count
----------------------------------  -------
all                                       1
step00_methylation_tag_check              1
step01_generate_personalized_genome       1 # skip if diploid assembly is provided
step02_align                              1 # skip if BAM is provided
step03_make_chain                         1 # skip if chain files are provided
step04_call_methylation                   1 # skip if methylation BED files are provided
step05_liftover_hap1                      1
step05_liftover_hap2                      1
step06_chromAssign                        1
step07_check_XX_XY                        1
step08_parent_of_origin_prediction       23
step09_cleaning_output                    1
total                                    33
```

The most time-consuming step is `step02_align`, and its runtime depends on the sequencing coverage of the ONT or HiFi data. The most memory-intensive step is `step03_make_chain`.

## Input Modes

When providing a genome FASTA, choose one of these modes:

1. Personalized genome mode: `--personalized_genome` plus haplotype names provided with `--hap1_name` and `--hap2_name`. For example, if your assembly has contigs named as below:
	```bash
	contig1_haplotype1
	contig2_haplotype1
	...
	contig100_haplotype2
	contig101_haplotype2
	```

	`--hap1_name` should be `haplotype1` and `--hap2_name` should be `haplotype2`.

2. Split FASTA mode: `--hap1_fa` and `--hap2_fa`, plus haplotype names provided with `--hap1_name` and `--hap2_name`.

At least one data input is required:

1. `--fastq`: FASTQ file(s) with methylation tags (`MM`/`Mm` or `ML`/`Ml`). If FASTQ is provided, all steps run starting from alignment.
2. `--bam`: BAM file with methylation tags. If BAM is provided, `pooch-prediction` starts from methylation calling.
3. `-met` (`--metbed`): BED file of methylation calls in personalized-genome coordinates. The BED file should have the following columns: chromosome, start, end, total depth, methylated read count.
	```bash
	chr22_1 10637   10638   16      16
	chr22_1 10655   10656   16      14
	```
	If you use ONT or HiFi data from brain tissue, which is enriched in DNA modifications other than 5mC, such as 5hmC, please use only 5mC calls.

4. `-m1` (`--met_hap1`) and `-m2` (`--met_hap2`): per-haplotype methylation BED or bigWig files in personalized-genome coordinates. Supply both files together. BED files use the five columns shown above.
5. `-m1r` (`--met_hap1_on_ref`) and `-m2r` (`--met_hap2_on_ref`): per-haplotype methylation BED files already lifted over to reference coordinates, using the same five-column format. Supply both files together.

Use `--chain_hap1` and `--chain_hap2` to supply precomputed chains that map each haplotype's personalized coordinates to the model reference (CHM13 by default). Both plain `.chain` and gzip-compressed `.chain.gz` files are accepted. With both chains and `-m1`/`-m2`, you can omit the genome FASTA inputs. To have Pooch generate the chains, supply `--reference` and a genome FASTA input mode.

## Quick Start

The examples below assume that you are running commands from `pooch-workflow/`, either in a local installation or inside the container at `/opt/Pooch/pooch-workflow/`.

### 1) Personalized diploid genome + FASTQ

```bash
./pooch-prediction \
	--reference ref.fa \
	--personalized_genome personalized.fa \
	--hap1_name haplotype1 \
	--hap2_name haplotype2 \
	--fastq reads_1.fastq.gz,reads_2.fastq.gz \
	--platform ONT
```

- `--reference`: reference genome used by the pre-trained model
- `--hap1_name` / `--hap2_name`: haplotype labels as they appear in the personalized FASTA
- `--platform`: `ONT` or `HiFi`

### 2) Split haplotype FASTA files + BAM

```bash
./pooch-prediction \
	--reference ref.fa \
	--hap1_fa sample.hap1.fa \
	--hap2_fa sample.hap2.fa \
	--hap1_name haplotype1 \
	--hap2_name haplotype2 \
	--bam sample.pri.bam \
	--platform ONT
```

### 3) Combined methylation BED + precomputed chains

```bash
./pooch-prediction \
	-met sample.bed \
	--chain_hap1 sample.hap1_to_chm13.chain \
	--chain_hap2 sample.hap2_to_chm13.chain
```

### 4) Per-haplotype methylation BED or bigWig + precomputed chains

```bash
./pooch-prediction \
	-m1 sample.hap1.bed \
	-m2 sample.hap2.bed \
	--chain_hap1 sample.hap1_to_chm13.chain \
	--chain_hap2 sample.hap2_to_chm13.chain
```

You can also pass bigWig files (e.g. `sample.hap1.bw` and `sample.hap2.bw`) to `-m1` and `-m2`. BigWig input requires `bigWigToBedGraph` on `PATH`.

### 5) Per-haplotype reference-coordinate methylation BED files

```bash
./pooch-prediction \
	-m1r sample.hap1.chm13.bed \
	-m2r sample.hap2.chm13.bed \
	-o sample \
	-d pooch_out
```

### 6) Dry run before execution

```bash
./pooch-prediction \
	--reference ref.fa \
	--personalized_genome personalized.fa \
	--hap1_name haplotype1 \
	--hap2_name haplotype2 \
	--fastq reads.fastq.gz \
	--platform ONT \
	--dry-run
```

### 7) Mark outputs as up to date

```bash
./pooch-prediction \
	--reference ref.fa \
	--personalized_genome personalized.fa \
	--hap1_name haplotype1 \
	--hap2_name haplotype2 \
	--fastq reads.fastq.gz \
	--platform ONT \
	--touch
```

### 8) Submit each rule as a cluster job

```bash
./pooch-prediction \
	--reference ref.fa \
	--personalized_genome personalized.fa \
	--hap1_name haplotype1 \
	--hap2_name haplotype2 \
	--fastq reads.fastq.gz \
	--platform ONT \
	--grid \
	--grid-opts "--partition=norm"
```

- `--grid`: automatically submits each rule as a cluster job and determines its resource requirements
- `--grid-opts`: extra scheduler options, e.g. set a partition when no default is configured


### Primary Outputs

The workflow targets:

- `OUTDIR/chain/REF_NAME_to_SAMPLE.chromAssign.all.txt`
- `OUTDIR/chain/REF_NAME_to_SAMPLE.chromAssign.filtered.txt`
- `OUTDIR/prediction/SAMPLE.predict.out`

Example rows from `SAMPLE.predict.out`:

| Sample | LeftOpHapLabel | RightOpHapLabel | LeftHapPredictedOrigin | RightHapPredictedOrigin | PredictProb_Maternal-Paternal | PredictProb_Paternal-Maternal | PredictionCorrect | Chrom |
| --- | --- | --- | --- | --- | ---: | ---: | --- | --- |
| GM03417_ONT_Winnowmap2 | Hap1 | Hap2 | Paternal | Maternal | 0.00103682 | 0.998963 | Unknown | chr1 |
| GM03417_ONT_Winnowmap2 | Hap1 | Hap2 | Maternal | Paternal | 0.999887 | 0.000113318 | Unknown | chr2 |
| GM03417_ONT_Winnowmap2 | Hap1 | Hap2 | Maternal | Paternal | 0.658104 | 0.341896 | Unknown | chr3 |
| GM03417_ONT_Winnowmap2 | Hap1 | Hap2 | Paternal | Maternal | 0.00135033 | 0.99865 | Unknown | chr4 |

The probability columns are calculated for the maternal-paternal comparison, where `LeftOpHapLabel` represents the left side of the comparison and `RightOpHapLabel` represents the right side. The `PredictProb_Maternal-Paternal` column gives the probability that `LeftOpHapLabel` is maternal and `RightOpHapLabel` is paternal, while `PredictProb_Paternal-Maternal` gives the probability that `LeftOpHapLabel` is paternal and `RightOpHapLabel` is maternal. For example, for chromosome 1, Hap1 is predicted to be paternal and Hap2 is predicted to be maternal.

Example rows from `REF_NAME_to_SAMPLE.chromAssign.all.txt`:

| Chrom | Contig | Strand | AlignBlock |
| --- | --- | --- | ---: |
| chr1 | haplotype1-0000015 | + | 79653 |
| chr1 | haplotype1-0000022 | + | 729435 |
| chr1 | haplotype1-0000031 | + | 228362455 |
| chr1 | haplotype2-0000078 | + | 107998824 |
| chr1 | haplotype2-0000079 | + | 122440753 |

Three contigs from haplotype 1 and two contigs from haplotype 2 are assigned to chromosome 1. Haplotype 1 is predicted to be paternal, and haplotype 2 is predicted to be maternal. Therefore, the first three contigs correspond to the paternal copy of chromosome 1, and the last two contigs correspond to the maternal copy of chromosome 1.

## Training Workflow

Use `pooch-training` to train chromosome-specific parent-of-origin classifiers from a cohort of samples with known maternal and paternal haplotype labels. The training workflow builds methylation matrices, filters CpGs by missingness, creates differential methylation datasets, fits chromosome-specific elastic-net logistic regression models, and writes a summary of selected CpGs and cross-validation performance.

### Pipeline at a Glance

```bash
job                         count
------------------------  -------
step01_Make_Pooch_Inputs       22
step02_Train_Model             22
step03_cleaning_output          1
all                             1
total                          46
```

Required inputs are an FOFN and a sex map:

- `--fofn`: tab-delimited file listing training methylation BED files for both haplotypes. The BED file paths must be visible from the execution environment; in a container, use bound paths inside the container, such as `/work/...`. The BED files should use the same reference genome coordinates to ensure that the differential methylation profiles are coordinate-matched.

```bash
sample1    Paternal    /directory/to/methylation/file/sample1.paternal.liftover_to_ref.bed
sample1    Maternal    /directory/to/methylation/file/sample1.maternal.liftover_to_ref.bed
...
sample10   Paternal    /directory/to/methylation/file/sample10.paternal.liftover_to_ref.bed
sample10   Maternal    /directory/to/methylation/file/sample10.maternal.liftover_to_ref.bed
```

- `--sex_map`: tab-delimited sample sex map used to handle sex-chromosome training. Sex values should be `Male` or `Female`.
```bash
sample1    Male
...
sample10   Female
```

Basic training command:

```bash
./pooch-training \
	--fofn input.fofn \
	--sex_map sex.txt
```

Train only selected chromosomes:

```bash
./pooch-training \
	--fofn input.fofn \
	--sex_map sex.txt \
	--chroms chr1,chr2,chr3
```

### Main Outputs

The main training outputs are written to `OUTDIR/training/`:

- `elasticnet_bestmodel_CHROM.pkl`: fitted model for each chromosome
- `elasticnet_model_gridsearch_CHROM.pkl`: full grid-search object for each chromosome
- `elasticnet_selected_cpgs_CHROM.csv`: selected CpG summary and model statistics
```bash
original_CpG,selected_CpG,cv_auc,best_c,best_l1_ratio,chrom
255,196,1.0000,1000,0,chr1
```

- `OUTPUT_PREFIX.training.out`: concatenated training summary across chromosomes
```bash
original_CpG,selected_CpG,cv_auc,best_c,best_l1_ratio,chrom
255,196,1.0000,1000,0,chr1
863,603,1.0000,1000,0,chr2
82,72,1.0000,1000,0,chr3
368,271,1.0000,1000,0,chr4
```

Run `./pooch-training --help` for all training options.
