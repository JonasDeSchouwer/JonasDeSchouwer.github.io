import { getCollection } from 'astro:content';

/** Published posts, newest first. Drafts are included in `astro dev` only. */
export async function getPosts() {
  const posts = await getCollection('blog', ({ data }) => import.meta.env.DEV || !data.draft);
  return posts.sort((a, b) => b.data.date.valueOf() - a.data.date.valueOf());
}

/** Frontmatter is not run through SmartyPants: curl straight quotes. */
export const smartQuotes = (s: string) => s.replace(/"([^"]*)"/g, '“$1”').replace(/'/g, '’');

/** Frontmatter descriptions may use `*italics*`; strip the markers for plain-text contexts. */
export const plain = (s: string) => smartQuotes(s.replace(/\*/g, '').trim());
