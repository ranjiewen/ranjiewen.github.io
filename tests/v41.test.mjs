import assert from 'node:assert/strict'
import test from 'node:test'
import {budget, layer, trace} from '../src/components/v41/model.ts'

test('KV owners, local indexers and projection widths',()=>{
  const ids=Array.from({length:40},(_,i)=>i)
  assert.deepEqual(ids.filter(i=>layer(i).kv===i),[2,8,14,20])
  assert.deepEqual(ids.filter(i=>layer(i).index===i),[2,8,14,20,24,28,32,36])
  for(const i of ids) for(const decode of [true,false]){
    const t=decode?8:128
    const [net,att,moe]=trace(i,t,decode).map(groups=>groups.flatMap(g=>g.rows))
    assert.equal(net.at(-1)[3],decode?'IDs [8]':'IDs [1]')
    assert.equal(att.find(row=>row[0]==='Q 升维')[3],'['+t+','+(layer(i).index===i?36864:32768)+']')
    assert.equal(att.some(row=>row[0]==='生成 Z'),i===layer(i).kv)
    assert.equal(moe.at(-1)[3],'Yₘ ['+t+',5120]')
  }
})

test('block alignment, state slot and maximal concurrency under fixed assumptions',()=>{
  for(const ep of [8,16,32,64]) for(const width of [288,528]) for(const n of [4096,131072,1048576]){
    const m=budget(ep,32,n,width,16,8)
    assert.equal(m.block%128,0)
    assert.equal(m.block%width,0)
    if(width===288)assert.equal(m.block,114048)
    assert.equal(m.state,2749824)
    for(const cap of [96,144]){
      const k=m.fit(cap)
      if(k>=0)assert.ok(m.used(k)<=cap)
      assert.ok(m.used(k+1)>cap)
    }
  }
})

import {modules} from '../src/components/v41/modules.ts'
import {activations} from '../src/components/v41/model.ts'

test('expanded modules follow the actual execution branch',()=>{
  for(let id=0;id<40;id++)for(const decode of [false,true]){
    const text=[0,1,2].map(tab=>{
      const paths=modules(id,decode?8:128,decode,tab)
      for(const path of paths){
        assert.ok(path.levels.length>=2)
        for(const row of path.levels) for(const [op,shape] of row){
          assert.ok(op && shape)
          assert.doesNotMatch(op+shape,/undefined|NaN/)
        }
      }
      return paths.map(p=>p.name).join('/')
    })
    assert.equal(text[0].includes('Engram'),id===1||id===14)
    assert.equal(text[1].includes('两份缓存写回'),[2,8,14,20].includes(id))
    assert.equal(text[1].includes('Indexer'),[2,8,14,20,24,28,32,36].includes(id))
    assert.equal(text[1].includes('复用 TopK'),id>=2&&layer(id).index!==id)
    assert.match(text[2],/Router.*共享专家.*路由专家.*Combine/)
  }
})

test('published EP16 example and cache substitution',()=>{
  const fp4=budget(16,32,131072,288,16,8)
  const fp8=budget(16,32,131072,528,16,8)
  assert.equal(fp4.slots,26)
  assert.equal(fp4.stateSlots(128),154)
  assert.equal(fp4.cache(128),128*1024*114048+154*2749824)
  assert.equal(fp4.weights.toFixed(3),'44.399')
  assert.equal(fp4.used(128).toFixed(3),'82.716')
  assert.deepEqual([fp4.fit(96),fp4.fit(144)],[246,675])
  assert.deepEqual([fp8.block,fp8.fit(96),fp8.fit(144)],[194304,146,401])
  assert.equal(fp4.weights,fp8.weights)
  assert.equal(budget(16,32,129,288,16,8).request,2*fp4.block)
})

test('T and received rows vary independently in activation examples',()=>{
  const sizes=activations(4096,1024).map(row=>row[2]/2**20)
  assert.deepEqual(sizes,[160,256,32,8,33,36,9])
  assert.equal(activations(4096,0).at(-1)[2],0)
})
