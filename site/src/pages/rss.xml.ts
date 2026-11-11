import rss from '@astrojs/rss';
import type { APIContext } from 'astro';
import { getPosts, plain } from '../posts';
import { SITE } from '../site';

export async function GET(context: APIContext) {
  const posts = await getPosts();
  return rss({
    title: SITE.name,
    description: SITE.description,
    site: context.site!,
    items: posts.map((p) => ({
      title: p.data.title,
      description: plain(p.data.description),
      pubDate: p.data.date,
      link: `/blog/${p.id}/`,
    })),
  });
}
