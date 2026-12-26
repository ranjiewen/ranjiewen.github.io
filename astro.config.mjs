import { defineConfig } from 'astro/config'
import starlight from '@astrojs/starlight'
export default defineConfig({site:'https://ranjiewen.github.io',integrations:[starlight({
 title:'Ranjiewen',defaultLocale:'root',locales:{root:{label:'简体中文',lang:'zh-CN'}},
 sidebar:['archives',...['LLM Inference','Kernel Optimization','Ascend NPU','Engineering','Others'].map(label=>({label,items:[{autogenerate:{directory:label.toLowerCase().replaceAll(' ','-')}}],collapsed:true})),'about'],
 customCss:['./src/style.css']
})]})
