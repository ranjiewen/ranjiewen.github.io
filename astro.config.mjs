import { defineConfig } from 'astro/config'
import starlight from '@astrojs/starlight'

function section(label, directory = label.toLowerCase().replaceAll(' ', '-')) {
  return { label, items: [{ autogenerate: { directory } }], collapsed: true }
}

export default defineConfig({site:'https://ranjiewen.github.io',integrations:[starlight({
 title:'Ranjiewen',defaultLocale:'root',locales:{root:{label:'简体中文',lang:'zh-CN'}},
 sidebar: [
   'archives',
   section('LLM Inference'),
   section('Kernel Optimization'),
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
           { label: 'DeepGEMM MegaMoE · 源码深度解析', link: '/ascend-npu/deepgemm-megamoe/' },
         ],
       },
     ],
   },
   section('Engineering'),
   section('Others'),
   'about',
 ],
 customCss:['./src/style.css']
})]})
