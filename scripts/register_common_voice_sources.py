from importlib import import_module
import sys
from voxtream.utils.dataset.multilingual import multilingual_corpus as corpus
for kind in ('scripted', 'spontaneous'):
    name = f'common-voice-{kind}'
    source = corpus.Source(name, name, speaker='client_id')
    corpus.SOURCES.append(source)
    corpus.SOURCE_BY_FOLDER[name] = source
prepare_module = import_module(sys.argv.pop(1))
prepare_module.main()
