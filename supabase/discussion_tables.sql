-- SEDG "Join the conversation" tables.
-- Run once in Supabase: Dashboard → SQL Editor → New query → paste this file → Run.
-- Safe to run again. Separate from the comments table, so "Raise an issue" is unaffected.

create table if not exists public.discussion_topics (
  id         bigint generated always as identity primary key,
  title      text not null check (char_length(title) between 3 and 150),
  name       text check (name is null or char_length(name) <= 60),
  is_seed    boolean not null default false,
  created_at timestamptz not null default now()
);

create table if not exists public.discussion_posts (
  id         bigint generated always as identity primary key,
  topic_id   bigint not null references public.discussion_topics(id) on delete cascade,
  name       text check (name is null or char_length(name) <= 60),
  comment    text not null check (char_length(comment) between 1 and 2000),
  created_at timestamptz not null default now()
);

create index if not exists discussion_posts_topic_idx on public.discussion_posts (topic_id, created_at);

-- Anyone can read and add topics/replies; nobody can edit or delete from the website
-- (moderate in the Supabase Table Editor).
alter table public.discussion_topics enable row level security;
alter table public.discussion_posts  enable row level security;

grant select, insert on public.discussion_topics to anon, authenticated;
grant select, insert on public.discussion_posts  to anon, authenticated;
grant usage on sequence public.discussion_topics_id_seq to anon, authenticated;
grant usage on sequence public.discussion_posts_id_seq  to anon, authenticated;

drop policy if exists "discussion topics are public" on public.discussion_topics;
create policy "discussion topics are public" on public.discussion_topics
  for select to anon, authenticated using (true);

drop policy if exists "anyone can start a topic" on public.discussion_topics;
create policy "anyone can start a topic" on public.discussion_topics
  for insert to anon, authenticated with check (is_seed = false);

drop policy if exists "discussion posts are public" on public.discussion_posts;
create policy "discussion posts are public" on public.discussion_posts
  for select to anon, authenticated using (true);

drop policy if exists "anyone can reply" on public.discussion_posts;
create policy "anyone can reply" on public.discussion_posts
  for insert to anon, authenticated with check (true);

-- Starter topics (added once)
insert into public.discussion_topics (title, name, is_seed)
select t.title, 'SEDG team', true
from (values
  (1, 'Can You Tell Synthetic Responses from Human Responses?'),
  (2, 'When Does Synthetic Data Help—and Where Does It Fall Short?'),
  (3, 'Do Personas Actually Improve Synthetic Data Quality?'),
  (4, 'Can Synthetic Data Replicate Findings from Human Studies?')
) as t(ord, title)
where not exists (select 1 from public.discussion_topics d where d.title = t.title)
order by t.ord;
