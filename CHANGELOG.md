# Changelog

All notable changes to POOCH will be documented in this file.

The project follows [Semantic Versioning](https://semver.org/).

## [0.1.7] - 2026-12-16

### Changed
- Remove module loading.

### Performance
- Check modkit output and logs to confirm if it has been complete
- number of forks during chain generation could be controled with --chain_minimap2_max_forks option, default is 1
- Stream gzipped methylation BEDs into XIST intersect
- Stream gzipped methylation BEDs into XIST intersect
- Compress ONT methylation BED outputs
- Compress HiFi filtered methylation BED output
- Fail incomplete nf-LO chain generation
- Compress ONT methylation BED outputs

## [0.1.6] - 2026-12-10

### Fixed
- detect chrY from full chromosome assignments

## [0.1.5] - 2026-12-10

### Added
- Record prediction run metadata, including input paths, workflow options, Pooch version, and tool versions.

### Fixed
- Normalize prediction wrapper input paths before changing Snakemake's working directory.
- Preserve comma-separated FASTQ lists in the prediction workflow.
- Pass custom FOFN and sex map inputs through the prediction DAG.
- Run workflow helper scripts with Bash.
- Quote prediction helper arguments passed from Snakemake.
- Remove `eval` from liftover and parent-of-origin prediction helper scripts.
- Fix parent-of-origin prediction argument handling.
- Clarify `-met` and `--metbed` usage in the README.

### Documentation
- Document BigWig and container usage.


## [0.1.4] - 2026-09-27

### Added
- Add Docker image build support.
- Add BigWig methylation support.

### Fixed
- Update chrX slope-adjusted model handling.
- Update README release download instructions.

## [0.1.3] - 2026-09-27

### Fixed
- clean prefix

## [0.1.1] - 2026-09-27

### Added
- add slurm
- pkgs for chain file generation added to yml file.

### Fixed
- enables slurm
- chain files solely also are acceptable
- make symlink of methylation when MET_HAP_ON_REF_FILEs are given
- generate chromAssigns.filtered.txt using MET_HAP2_ON_REF_FILE before launch nextflow pipeline
- output file is bed.gz
- change modkit version to 0.6.4
- add rustybam
- uscs tools added
- tmp folder reset
- chmod 777
- add java
- remove crossmap from tool check
- add --chromid a and change from crossmap to CrossMap
- detect Mm tag
- fix bug in pooch-predict

## [0.1.0] - 2026-09-25

### Fixed
- update release workflow permissions

## 0.1.0

### Added

- Initial public release of POOCH.
- Parent-of-origin classification of haplotypes.
- Chromosome assignment of near-complete genome assemblies.
- Support for ONT and PacBio HiFi sequencing data.
- Support for personalized diploid genome or split haplotype FASTA input.
- Support for FASTQ, BAM, and methylation BED input modes.
- Methylation liftover to reference genome coordinates.
- Parent-of-origin prediction per chromosome.
