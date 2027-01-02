import { defineConfig } from 'astro/config'
import starlight from '@astrojs/starlight'

function section(label, directory = label.toLowerCase().replaceAll(' ', '-')) {
  return { label, items: [{ autogenerate: { directory } }], collapsed: true }
}

export default defineConfig({site:'https://ranjiewen.github.io',integrations:[starlight({
 title:'Ranjiewen',defaultLocale:'root',locales:{root:{label:'简体中文',lang:'zh-CN'}},
 sidebar: [
   'archives',
   {
     label: 'LLM 推理',
     collapsed: true,
     items: [
       section('DeepInfer', 'llm-inference/deepinfer'),
       section('SGLang', 'llm-inference/sglang'),
     ],
   },
   {
     label: '算子优化',
     collapsed: true,
     items: [
       section('Ascend C', 'kernel-optimization/ascend-c'),
       section('CCE', 'kernel-optimization/cce'),
       section('TileLang', 'kernel-optimization/tilelang'),
       {
         label: 'Triton',
         collapsed: true,
         items: [
           { autogenerate: { directory: 'kernel-optimization/triton' } },
           { label: 'SFA 推理算子', link: '/kernel-optimization/triton/sfa/' },
         ],
       },
     ],
   },
   {
     label: 'Ascend NPU',
     collapsed: true,
     items: [
       section('硬件架构', 'ascend-npu/architecture'),
       section('HCCL', 'ascend-npu/hccl'),
       {
         label: '经典算子',
         collapsed: true,
         items: [
           { autogenerate: { directory: 'ascend-npu/classic-operators' } },
           { label: 'MegaMoE 源码解析', link: '/ascend-npu/deepgemm-megamoe/' },
         ],
       },
     ],
   },
   section('工程实践', 'engineering'),
   section('阅读笔记', 'others'),
   'about',
 ],
 customCss:['./src/style.css']
})]})
