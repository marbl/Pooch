#!/bin/bash
set -euo pipefail

# Lift BED or bigWig methylation calls from personalized to reference coordinates.
personal_methylation=$1
main_dir=$2
sample=$3
haplotype=$4
chain=$5
output_bed=${6:-"$main_dir/methylation/${sample}_${haplotype}.meth.CHM13.bed.gz"}

mkdir -p "$(dirname "$output_bed")"
work_dir=$(mktemp -d "$(dirname "$output_bed")/.${sample}_${haplotype}.liftover.XXXXXXXX")
trap 'rm -rf -- "$work_dir"' EXIT

for tool in CrossMap bedtools; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "Error: $tool is not installed or not in PATH." >&2
        exit 1
    fi
done

scale=1
case "${personal_methylation,,}" in
    *.bw|*.bigwig)
        if ! command -v bigWigToBedGraph >/dev/null 2>&1; then
            echo "Error: bigWigToBedGraph is required for bigWig methylation input." >&2
            exit 1
        fi
        bigWigToBedGraph "$personal_methylation" "$work_dir/input.bed"
        personal_methylation="$work_dir/input.bed"
        scale=$(awk '$4 > 1 { print 0.01; found=1; exit } END { if (!found) print 1 }' "$personal_methylation")
        ;;
esac

# GNU gzip -cdf accepts both plain and gzip-compressed local files.
gzip -cdf -- "$chain" > "$work_dir/input.chain"
# Keep exact source sequence names when available; otherwise try the suffix after '#'.
gzip -cdf -- "$personal_methylation" | awk -v OFS='\t' -v scale="$scale" '
    FNR == NR { if ($1 == "chain") source[$3]=1; next }
    !($1 in source) { sub(/^.*#/, "", $1) }
    $1 in source {
        $1=$1
        if (scale != 1) $4=sprintf("%.10g", $4 * scale)
        print
    }
' "$work_dir/input.chain" - > "$work_dir/source.bed"

for strand in + -; do
    awk -v strand="$strand" '
        $1 == "chain" { keep=($10 == strand) }
        keep
    ' "$work_dir/input.chain" > "$work_dir/$strand.chain"
    : > "$work_dir/$strand.bed"
    if [[ ! -s "$work_dir/$strand.chain" ]]; then
        continue
    fi

    CrossMap bed --chromid n "$work_dir/$strand.chain" "$work_dir/source.bed" "$work_dir/lifted.$strand.bed"

    if [[ "$strand" == "-" ]]; then
        # Apply the existing reverse-strand CpG adjustment and preserve the count/proportion fields.
        awk -F '\t' -v OFS='\t' '$2 > 0 { $2--; $3--; print }' "$work_dir/lifted.$strand.bed" > "$work_dir/$strand.bed"
    else
        mv "$work_dir/lifted.$strand.bed" "$work_dir/$strand.bed"
    fi
done

cat "$work_dir/+.bed" "$work_dir/-.bed" | sed '/^chr/!s/^/chr/' | bedtools sort -i - > "$work_dir/final.bed"
if [[ ! -s "$work_dir/final.bed" ]]; then
    echo "Error: no methylation loci from $personal_methylation mapped through $chain." >&2
    exit 1
fi
case "${output_bed,,}" in
    *.gz)
        gzip -c "$work_dir/final.bed" > "$output_bed"
        ;;
    *)
        mv -f -- "$work_dir/final.bed" "$output_bed"
        ;;
esac
