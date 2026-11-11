// @ts-check
import { defineConfig } from 'astro/config';
import mdx from '@astrojs/mdx';
import sitemap from '@astrojs/sitemap';
import { unified } from '@astrojs/markdown-remark';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import remarkCitations from './src/plugins/remark-citations.mjs';
import remarkSidenotes from './src/plugins/remark-sidenotes.mjs';
import watchBib from './src/plugins/watch-bib.mjs';

export default defineConfig({
  site: 'https://www.jonasdeschouwer.me',
  integrations: [mdx(), sitemap()],
  markdown: {
    // Astro 7 defaults to the Sätteri processor, which does not run remark/rehype
    // plugins. We need unified for math, citations and sidenotes. MDX inherits it.
    processor: unified({
      // Order matters: citations inside footnotes are resolved before the
      // footnotes are moved into sidenotes.
      remarkPlugins: [remarkMath, remarkCitations, remarkSidenotes],
      rehypePlugins: [[rehypeKatex, { strict: false, trust: false }]],
    }),
    shikiConfig: {
      themes: { light: 'github-light', dark: 'github-dark-dimmed' },
    },
  },
  vite: {
    plugins: [watchBib()],
  },
});
