import { defineCollection } from 'astro:content';
import { glob } from 'astro/loaders';
import { z } from 'astro/zod';

const blog = defineCollection({
  // One folder per post: src/content/blog/<slug>/index.mdx, with its figures next to it.
  loader: glob({ base: './src/content/blog', pattern: '**/index.{md,mdx}', generateId: ({ entry }) => entry.split('/')[0] }),
  schema: z.object({
    title: z.string(),
    /** One or two sentences. `*text*` renders as italics in the post header. */
    description: z.string(),
    date: z.coerce.date(),
    updated: z.coerce.date().optional(),
    authors: z
      .array(z.object({ name: z.string(), url: z.url().optional(), affiliation: z.string().optional() }))
      .default([{ name: 'Jonas De Schouwer', url: 'https://www.jonasdeschouwer.me' }]),
    /** Path to a .bib file, relative to the post file. Read by src/plugins/remark-citations.mjs. */
    bibliography: z.string().optional(),
    /** Citation key for the "Cite this post" BibTeX block. */
    citeKey: z.string().optional(),
    draft: z.boolean().default(false),
  }),
});

export const collections = { blog };
