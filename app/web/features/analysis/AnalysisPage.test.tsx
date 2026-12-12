import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { beforeEach, expect, it, vi } from 'vitest';
import { AnalysisPage } from './AnalysisPage';
import { ModelAnalysisView } from '@shared/features/analysis/ModelAnalysisView';
import { averagePrecision, expertPrecision, layerPrecision } from '@shared/features/analysis/analysis-data';
import { modelObjects } from '../../shared/api/resources/modelObjects';
import type { ModelAnalysis, ModelDescription } from '../../shared/api/resources/modelObjects';
const mocks=vi.hoisted(()=>({ selected:'local-model', setSelected:vi.fn() }));
vi.mock('../../app/RuntimeProvider',()=>({useRuntime:()=>({models:[{id:'local-model',name:'Checkpoint',source:'local',state:'unloaded',bytes:10,activeRequests:0,settings:{}},{id:'other-model',name:'Other',source:'local',state:'unloaded',bytes:10,activeRequests:0,settings:{}}],selectedModel:mocks.selected,setSelectedModel:mocks.setSelected,connectionRevision:0})}));
vi.mock('../settings/SettingsProvider',()=>({useSettings:()=>({tr:(_zh:string,en:string)=>en})}));
vi.mock('../../shared/api/resources/modelObjects',()=>({modelObjects:{analysis:vi.fn()}}));
const tr=(_zh:string,en:string)=>en;
const fixture=():ModelAnalysis=>({
  architecture:'qwen',config:{hidden_size:16},graph:{architecture:'qwen',graph:{kind:'causal_lm',backbone:'hybrid'},topology:{text_layers:2},capabilities:['text','vision'],components:[{kind:'text',tensor_root:'model',implementation:'transformer',policy:'required'},{kind:'vision',tensor_root:'vision',implementation:'vision_encoder',policy:'optional'}]},
  tensors:{
    'source.block.0.gate.weight':{canonicalName:'model.block.0.mlp.experts.gate.weight',shape:[10,10],dtype:'TQ2',nbytes:25,layer:0,category:'routed_experts',projection:'gate',parameters:100,bitsPerWeight:2},
    'source.block.1.query.weight':{canonicalName:'model.block.1.attention.query.weight',shape:[10,10],dtype:'F8',nbytes:100,layer:1,category:'attention',projection:'query',parameters:100,bitsPerWeight:8},
  },
  experts:[{tensor:'gate',layer:0,expert:0,projection:'gate',parameters:100,storedBytes:25,bitsPerWeight:2,granularity:'expert'},{tensor:'gate',layer:0,expert:1,projection:'gate',parameters:900,storedBytes:675,bitsPerWeight:6,granularity:'expert'},{tensor:'up',layer:0,expert:0,projection:'up',parameters:100,storedBytes:50,bitsPerWeight:4,granularity:'expert'}],warnings:['Partial attention metadata'],
});
const fillRect=vi.fn();
beforeEach(()=>{vi.clearAllMocks();mocks.selected='local-model';vi.mocked(modelObjects.analysis).mockResolvedValue(fixture());vi.spyOn(HTMLCanvasElement.prototype,'getContext').mockReturnValue({clearRect:vi.fn(),fillRect,fillStyle:''} as unknown as CanvasRenderingContext2D);});
it('reads an unloaded model by ID and displays the actual architecture components',async()=>{
  render(<AnalysisPage/>);expect(screen.getByRole('status')).toHaveTextContent('Reading model…');
  expect(await screen.findByRole('heading',{name:'Model structure'})).toBeInTheDocument();expect(modelObjects.analysis).toHaveBeenCalledExactlyOnceWith('local-model',expect.any(AbortSignal));expect(screen.getByText('vision_encoder')).toBeInTheDocument();expect(screen.getByText('Partial attention metadata')).toBeInTheDocument();expect(screen.getAllByRole('img').filter(item=>item.tagName==='CANVAS')).toHaveLength(3);
});
it('weights expert averages by parameter count and keeps sparse cells empty',async()=>{
  render(<AnalysisPage/>);await screen.findByRole('heading',{name:'Combined expert precision'});
  expect(screen.getByText('Average 5.455 bpw')).toBeInTheDocument();expect(screen.getByText('Average 5.600 bpw')).toBeInTheDocument();
  const canvas=screen.getByRole('img',{name:'Combined expert precision · layer and expert precision'});fireEvent.keyDown(canvas,{key:'ArrowRight'});expect(canvas.closest('section')).toHaveTextContent('L0 · E1');expect(canvas.closest('section')).toHaveTextContent('6.000 bpw');
  expect(expertPrecision(fixture().experts!,'up').has('0:1')).toBe(false);expect(fillRect).toHaveBeenCalled();
});
it('filters real layer projections and searchable tensor names',async()=>{
  render(<AnalysisPage/>);await screen.findByRole('heading',{name:'Model structure'});fireEvent.click(screen.getByRole('tab',{name:'Layers and projections'}));
  fireEvent.change(screen.getByLabelText('Category'),{target:{value:'attention'}});fireEvent.change(screen.getByLabelText('Projection'),{target:{value:'query'}});
  expect(screen.getByRole('img',{name:'Bits per weight by layer'})).toBeInTheDocument();expect(screen.getByRole('button',{name:'L1 8.000 bpw'})).toBeInTheDocument();expect(screen.queryByRole('button',{name:'L0 2.000 bpw'})).not.toBeInTheDocument();
  fireEvent.click(screen.getByText('Tensor details'));fireEvent.change(screen.getByLabelText('Search tensors'),{target:{value:'attention.query'}});expect(screen.getByText('source.block.1.query.weight')).toBeInTheDocument();expect(screen.queryByText('source.block.0.gate.weight')).not.toBeInTheDocument();
});
it('does not invent per-expert data for a dense checkpoint',async()=>{
  vi.mocked(modelObjects.analysis).mockResolvedValue({...fixture(),experts:[]});render(<AnalysisPage/>);expect(await screen.findByText('This checkpoint has no per-expert precision data.')).toBeInTheDocument();expect(document.querySelector('canvas')).toBeNull();
  fireEvent.click(screen.getByRole('tab',{name:'Layers and projections'}));expect(screen.getByRole('button',{name:'L0 2.000 bpw'})).toBeInTheDocument();
});
it('refreshes after an explicit inspection failure',async()=>{
  vi.mocked(modelObjects.analysis).mockRejectedValueOnce(new Error('Inspector unavailable'));render(<AnalysisPage/>);expect(await screen.findByRole('alert')).toHaveTextContent('Inspector unavailable');fireEvent.click(screen.getByRole('button',{name:'Refresh'}));expect(await screen.findByRole('heading',{name:'Model structure'})).toBeInTheDocument();expect(screen.queryByRole('alert')).toBeNull();
});
it('a previous model response cannot replace the selected model analysis',async()=>{
  let finish:(value:ModelAnalysis)=>void=()=>{};vi.mocked(modelObjects.analysis).mockImplementationOnce(()=>new Promise(resolve=>{finish=resolve;}));const view=render(<AnalysisPage/>);const previousSignal=vi.mocked(modelObjects.analysis).mock.calls[0]![1]!;
  mocks.selected='other-model';vi.mocked(modelObjects.analysis).mockResolvedValue({...fixture(),architecture:'new-model'});view.rerender(<AnalysisPage/>);expect(previousSignal.aborted).toBe(true);await screen.findByText('new-model');finish({...fixture(),architecture:'stale-model'});await waitFor(()=>expect(screen.queryByText('stale-model')).toBeNull());
});
it('tensor paging preserves all records without mounting an unbounded table',()=>{
  const analysis=fixture();analysis.tensors=Object.fromEntries(Array.from({length:101},(_,index)=>[`tensor-${index}`,Object.values(fixture().tensors)[0]!]));render(<ModelAnalysisView analysis={analysis} tr={tr}/>);fireEvent.click(screen.getByText('Tensor details'));expect(screen.queryByText('tensor-100')).toBeNull();fireEvent.click(screen.getByRole('button',{name:'Next'}));expect(screen.getByText('tensor-100')).toBeInTheDocument();expect(screen.queryByText('tensor-0')).toBeNull();
});
it('missing precision is excluded instead of silently becoming zero',()=>{
  expect(averagePrecision([{parameters:100,bitsPerWeight:2},{parameters:900,bitsPerWeight:6},{parameters:10000,bitsPerWeight:null}])).toBe(5.6);
  const tensors=Object.values(fixture().tensors);expect(layerPrecision(tensors).map(point=>point.bitsPerWeight)).toEqual([2,8]);expect(averagePrecision([{parameters:100,bitsPerWeight:null}])).toBeNull();
});
