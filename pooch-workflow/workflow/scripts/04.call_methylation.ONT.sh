#! /bin/bash
set -euo pipefail

# Call methylation from PacBio HiFi reads using modkit
# Usage: ./01.call_methylation.sh <bam.file> <output.dir> <sample.name> <core>

BAM="$1"
mainDir="$2"
sample="$3"
CORE="$4"
Dip_genome="$5"
raw_bed="$mainDir/methylation/${sample}.pri.meth.bed"
raw_bed_gz="${raw_bed}.gz"
filtered_bed_gz="$mainDir/methylation/${sample}.pri.meth.filt.bed.gz"
modkit_log="$mainDir/methylation/${sample}_modkit.log"

# Make methylation directory
mkdir -p "$mainDir/methylation"

has_complete_outputs() {
    local expected_rows raw_rows

    [[ -s "$modkit_log" && -s "$filtered_bed_gz" ]] || return 1
    gzip -t -- "$filtered_bed_gz" || return 1

    expected_rows=$(sed -nE 's/.*Done, processed ([0-9]+) rows\..*/\1/p' "$modkit_log" | tail -n 1)
    [[ -n "$expected_rows" ]] || return 1

    if [[ -s "$raw_bed_gz" ]]; then
        gzip -t -- "$raw_bed_gz" || return 1
        raw_rows=$(gzip -cd -- "$raw_bed_gz" | wc -l) || return 1
    elif [[ -s "$raw_bed" ]]; then
        raw_rows=$(wc -l < "$raw_bed") || return 1
    else
        return 1
    fi

    [[ "$raw_rows" -eq "$expected_rows" ]]
}

echo "Methylation calling using Modkit"
if has_complete_outputs; then
    echo "Complete methylation outputs already exist; skipping Modkit pileup."
    exit 0
fi

echo "Existing methylation outputs are incomplete or unverified; generating fresh outputs."
tmp_dir=$(mktemp -d "$mainDir/methylation/.${sample}.modkit.XXXXXX")
trap 'rm -rf -- "$tmp_dir"' EXIT
tmp_raw_bed="$tmp_dir/${sample}.pri.meth.bed"
tmp_raw_bed_gz="${tmp_raw_bed}.gz"
tmp_filtered_bed_gz="$tmp_dir/${sample}.pri.meth.filt.bed.gz"
tmp_modkit_log="$tmp_dir/${sample}_modkit.log"

modkit pileup -t "$CORE" \
    --cpg --reference "$Dip_genome" \
    "$BAM" "$tmp_raw_bed" \
    --modified-bases 5mC --combine-strands \
    --log-filepath "$tmp_modkit_log"

expected_rows=$(sed -nE 's/.*Done, processed ([0-9]+) rows\..*/\1/p' "$tmp_modkit_log" | tail -n 1)
if [[ -z "$expected_rows" ]]; then
    echo "Error: Modkit exited without a completion record in $tmp_modkit_log" >&2
    exit 1
fi
if [[ ! -s "$tmp_raw_bed" ]]; then
    echo "Error: Modkit reported completion but produced no pileup: $tmp_raw_bed" >&2
    exit 1
fi

raw_rows=$(wc -l < "$tmp_raw_bed")
if [[ "$raw_rows" -ne "$expected_rows" ]]; then
    echo "Error: Modkit reported $expected_rows rows but wrote $raw_rows rows." >&2
    exit 1
fi

gzip -c -- "$tmp_raw_bed" > "$tmp_raw_bed_gz"
gzip -t -- "$tmp_raw_bed_gz"
gzip -cd -- "$tmp_raw_bed_gz" | grep -w "m" | cut -f 1,2,3,12,10 | gzip -c > "$tmp_filtered_bed_gz"
gzip -t -- "$tmp_filtered_bed_gz"

mv -f -- "$tmp_raw_bed_gz" "$raw_bed_gz"
mv -f -- "$tmp_filtered_bed_gz" "$filtered_bed_gz"
mv -f -- "$tmp_modkit_log" "$modkit_log"