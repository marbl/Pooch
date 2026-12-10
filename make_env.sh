mamba activate pooch

mamba env export --no-builds > environment.full.yml
sed -i '/^prefix:/d' environment.full.yml


mamba env export --from-history > environment.yml
sed -i '/^prefix:/d' environment.yml

pip freeze > requirements.full.txt
sed -i '/^prefix:/d' requirements.full.txt

tree -L 2