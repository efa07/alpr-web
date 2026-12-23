import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from anpr.config import load_config
from anpr.recognition.model_manager import ModelManager
from anpr.recognition.engines import FastPlateEngine

if __name__=='__main__':
    config=load_config(); manager=ModelManager(config)
    result=FastPlateEngine(manager).recognize(np.full((64,128,3),127,np.uint8))
    model=manager._models[config.primary_model]
    print(json.dumps({'providers':model.model.get_providers(),
        'inputs':[{ 'name':x.name,'shape':x.shape,'type':x.type } for x in model.model.get_inputs()],
        'outputs':[{ 'name':x.name,'shape':x.shape } for x in model.model.get_outputs()],
        'alphabet':model.config.alphabet,'slots':model.config.max_plate_slots,
        'warmup_ms':result.processing_time_ms,'status':manager.status()},indent=2))
