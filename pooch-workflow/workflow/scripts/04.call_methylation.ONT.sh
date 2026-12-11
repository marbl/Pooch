#! /bin/bash
set -euo pipefail

# Call methylation from PacBio HiFi reads using modkit
# Usage: ./01.call_methylation.sh <bam.file> <output.dir> <sample.name> <core>
if command -v module >/dev/null 2>&1; then
    module load modkit
    # ml modkit/0.4.1
fi

# check if modkit is available
if ! command -v modkit >/dev/null 2>&1; then
    echo "Error: modkit is not installed or not in PATH."
    exit 1
fi

BAM="$1"
mainDir="$2"
sample="$3"
CORE="$4"
Dip_genome="$5"
raw_bed="$mainDir/methylation/${sample}.pri.meth.bed"
raw_bed_gz="${raw_bed}.gz"
filtered_bed_gz="$mainDir/methylation/${sample}.pri.meth.filt.bed.gz"

# Make methylation directory
mkdir -p "$mainDir/methylation"


# Run Modkit pileup command
echo -e "Methylation calling using Modkit\n"

# mokit v0.6.2
cmd1="modkit pileup -t $CORE \
$BAM $raw_bed \
--log-filepath $mainDir/logs/${sample}_modkit.log" 

# modkit v0.6.1 test 
cmd2="modkit pileup -t $CORE --cpg --reference $Dip_genome \
$BAM $raw_bed \
--modified-bases 5mC \
--log-filepath $mainDir/methylation/${sample}_modkit.log" 

cmd3="modkit pileup -t $CORE \
--cpg --reference $Dip_genome \
$BAM $raw_bed \
--modified-bases 5mC --combine-strands \
--log-filepath $mainDir/methylation/${sample}_modkit.log" 

# modkit v0.4.1
cmd4="modkit pileup -t $CORE \
--preset traditional \
--ref $Dip_genome $BAM $raw_bed \
--log-filepath $mainDir/methylation/${sample}_modkit.log"

if [ -f "$raw_bed" ] || [ -f "$raw_bed_gz" ]; then
    echo "Methylation file already exists. Skipping Modkit pileup."
else
    echo "Running Modkit pileup command..."
    echo "CMD : $cmd3" &&
    eval $cmd3 
fi

raw_input=$raw_bed
if [ ! -f "$raw_input" ]; then
    raw_input=$raw_bed_gz
fi

# Filter columns that we need for downstream analysis (chr, start, end, coverage, and read modified)
gzip -cdf -- "$raw_input" | grep -w "m" |\
cut -f 1,2,3,12,10 | gzip -c > "$filtered_bed_gz"

if [ -f "$raw_bed" ]; then
    gzip -f -- "$raw_bed"
fi

# Clean up intermediate files
# rm "$mainDir/methylation/${sample}.pri.meth.bed"
